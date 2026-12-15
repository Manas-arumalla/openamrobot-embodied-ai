"""Closed-loop evaluation of a policy on stored scenarios (RC2-AG07). Needs MuJoCo. Writes report.json and episodes.csv.

    PYTHONPATH=. python tools/evaluate.py --task grocery-pick-lift --policy expert --split val --out ../outputs/eval_expert_val
    PYTHONPATH=. python tools/evaluate.py --task grocery-pick-lift --policy expert --split test --final --out ../outputs/eval_expert_test

A trained policy is plugged in by its loader, MODULE:FACTORY, called with the --policy-arg values; it returns a C9Actor
(evaluation/trained_policy.py), which acts in C9's names and degrees. --trained-on names the dataset it was trained on: the run is
refused if that dataset's cameras, joints, units or rate differ from the backend's.

    PYTHONPATH=. python tools/evaluate.py --policy my_loader:load_act --policy-arg checkpoint='"ckpt.pt"' \
        --trained-on ../outputs/ag04 --split val --out ../outputs/eval_act_val

Any Backend will do (--backend MODULE:CLASS, with --backend-arg NAME=JSON; default the temporary one), e.g. AG02's.

Build and debug on val. The test set is run once per policy, at the end: it needs --final, runs all of it, and won't overwrite a
report. The expert and holding still use no images, so on a backend that renders through `_render` (the temporary one, AG02's)
rendering is turned off for them, as in tools/expert_table.py; a trained policy gets every camera. Exits with 0 whatever the verdict: a FAIL is a result.
"""

import argparse
import importlib
import json
import pathlib
import sys
import time
from dataclasses import asdict

from oa_embodied_ai.evaluation.closed_loop import evaluate
from oa_embodied_ai.evaluation.trained_policy import C9Policy, read_dataset
from oa_embodied_ai.gym.backends.mujoco_temp import RENDER_MODES
from oa_embodied_ai.gym.backends.mujoco_ik import MujocoIk
from oa_embodied_ai.gym.expert import ScriptedExpert, load_expert_config
from oa_embodied_ai.gym.gate import load_gate
from oa_embodied_ai.gym.manifest import load_scene
from oa_embodied_ai.gym.scenarios import load_scenarios, scenario_path
from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.task import load_task
from tools.expert_table import HoldStill, open_backend   # open_backend turns rendering off, if it can
from tools.record_expert import DEFAULT_BACKEND, make_backend

SCRIPTED = ("expert", "hold")


def keyword_arguments(items, parser, flag):
    arguments = {}
    for item in items:
        name, sep, value = item.partition("=")
        try:
            if not sep:
                raise ValueError("no '='")
            arguments[name] = json.loads(value)
        except ValueError as error:
            parser.error(f"{flag} {item!r}: expected NAME=JSON ({error})")
    return arguments


def policy_for(name, backend, task, arguments=None):
    """(make_policy, settings, stand-ins) for a policy name, or for MODULE:FACTORY, a loader that returns a C9Actor."""
    if name == "expert":
        config, ik = load_expert_config(), MujocoIk(backend)
        return (lambda: ScriptedExpert(backend.layout, ik, config, object_body=task.object_body), asdict(config),
                [f"expert: {config.stand_in}"] if config.stand_in else [])
    if name == "hold":
        return lambda: HoldStill(backend.layout), {"action": "the first measured state, clipped to the limits"}, []
    module, _, factory = name.partition(":")
    actor = getattr(importlib.import_module(module), factory)(**(arguments or {}))
    settings = {"loader": name, "arguments": dict(arguments or {}), **dict(getattr(actor, "settings", {}))}
    return lambda: C9Policy(actor, backend.layout, backend.cameras, task.instruction), settings, []


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default=PICK_LIFT, help=f"the task, by its folder name under gym/config/tasks (default {PICK_LIFT})")
    parser.add_argument("--policy", required=True, help="expert, hold, or MODULE:FACTORY, a trained policy's loader")
    parser.add_argument("--policy-arg", action="append", default=[], metavar="NAME=JSON", help="a keyword argument for the loader")
    parser.add_argument("--trained-on", type=pathlib.Path, help="the dataset the trained policy was trained on (needed for a loader)")
    parser.add_argument("--label", help="the policy's name in the report (default --policy)")
    parser.add_argument("--backend", help=f"MODULE:CLASS of the Backend (default {DEFAULT_BACKEND})")
    parser.add_argument("--backend-arg", action="append", default=[], metavar="NAME=JSON",
                        help="a keyword argument for the backend, e.g. allow_unlocked=true")
    parser.add_argument("--render", choices=sorted(RENDER_MODES), help="the temporary backend's render mode; default the model's")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="folder for report.json and episodes.csv")
    parser.add_argument("--count", type=int, help="only the first COUNT val scenarios (a quick run; the verdict is INCOMPLETE)")
    parser.add_argument("--final", action="store_true", help="needed for --split test: this is the one run on the test set")
    args = parser.parse_args(argv)
    if args.split == "test":
        if not args.final:
            parser.error("--split test needs --final: the test set is run once, at the end")
        if args.count is not None:
            parser.error("--count is for val only: the gate needs every test scenario")
        if (args.out / "report.json").exists():
            parser.error(f"{args.out / 'report.json'} exists: the test set is run once; ask before running it again")
    if args.count is not None and args.count < 1:
        parser.error("--count must be at least 1")
    scripted = args.policy in SCRIPTED
    if not scripted and ":" not in args.policy:
        parser.error(f"--policy must be one of {SCRIPTED} or MODULE:FACTORY, not {args.policy!r}")
    if scripted and (args.trained_on or args.policy_arg):
        parser.error("--trained-on and --policy-arg are for a trained policy's loader")
    if not scripted and args.trained_on is None:
        parser.error("a trained policy needs --trained-on: its dataset is checked against the backend")
    policy_args = keyword_arguments(args.policy_arg, parser, "--policy-arg")
    backend_args = keyword_arguments(args.backend_arg, parser, "--backend-arg")

    task, gate = load_task(args.task), load_gate(args.task)
    scenario_set = load_scenarios(scenario_path(task.name, args.split), scene=load_scene(task.scene))   # refuses a set from another scene
    if scripted and args.render is not None:
        parser.error("--render is for a trained policy: the expert and holding still run with rendering off")
    if scripted:   # they use no images, which take most of the time
        backend = open_backend(args.backend or DEFAULT_BACKEND, backend_args)
        images_rendered = not hasattr(backend, "_render")   # open_backend replaced it, if the backend has one
    else:
        backend, images_rendered = make_backend(args.backend or DEFAULT_BACKEND, args.render, backend_args), True
    trained = None if scripted else read_dataset(args.trained_on)
    make_policy, settings, stand_ins = policy_for(args.policy, backend, task, policy_args)
    scenarios = scenario_set.scenarios[:args.count]
    started = time.monotonic()

    def progress(row):
        result = "invalid" if row.outcome is None else ("success" if row.outcome.success else row.outcome.failure)
        print(f"{row.scenario}: {result}  ({time.monotonic() - started:.0f} s)", file=sys.stderr, flush=True)

    label = args.label or args.policy
    report = evaluate(backend, make_policy, scenario_set, task, backend.layout, gate, label, policy_settings=settings,
                      extra_stand_ins=stand_ins, scenarios=scenarios, on_episode=progress, trained_on=trained)
    report.manifest["images_rendered"] = images_rendered
    report.manifest["render"] = args.render
    backend.close()
    report.write(args.out)
    summary = report.summary()
    low, high = summary["success_interval_95"]
    print(f"{label} on {summary['scenario_set']} ({summary['distribution']}): {summary['successes']}/{summary['episodes']} "
          f"succeeded, 95 % Wilson [{low:.3f}, {high:.3f}]; failures {summary['failures']}; "
          f"collisions {summary['prohibited_collisions']['total']}, limit violations {summary['joint_limit_violations']['total']}, "
          f"invalid {len(summary['invalid'])}")
    print(f"verdict: {summary['verdict']}" + (f" ({'; '.join(summary['reasons'])})" if summary["reasons"] else ""))
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
