"""Closed-loop evaluation of a policy on stored scenarios (RC2-AG07). Needs MuJoCo. Writes report.json and episodes.csv.

    PYTHONPATH=. python tools/evaluate.py --task grocery-pick-lift --policy expert --split val --out ../outputs/eval_expert_val
    PYTHONPATH=. python tools/evaluate.py --task grocery-pick-lift --policy expert --split test --final --out ../outputs/eval_expert_test

Build and debug on val. The test set is run once per policy, at the end: it needs --final, runs all of it, and won't overwrite a
report. The expert and holding still use no images, so rendering is turned off for them here; the evaluator itself renders.
Exits with 0 whatever the verdict: a FAIL is a result.
"""

import argparse
import pathlib
import sys
import time
from dataclasses import asdict

from oa_embodied_ai.evaluation.closed_loop import evaluate
from oa_embodied_ai.gym.backends.mujoco_ik import MujocoIk
from oa_embodied_ai.gym.expert import ScriptedExpert, load_expert_config
from oa_embodied_ai.gym.gate import load_gate
from oa_embodied_ai.gym.manifest import load_scene
from oa_embodied_ai.gym.scenarios import load_scenarios, scenario_path
from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.task import load_task
from tools.expert_table import HoldStill, open_backend   # open_backend turns rendering off


def policy_for(name, backend, task):
    """(make_policy, settings, stand-ins) for a policy name."""
    if name == "expert":
        config, ik = load_expert_config(), MujocoIk(backend)
        return (lambda: ScriptedExpert(backend.layout, ik, config, object_body=task.object_body), asdict(config),
                [f"expert: {config.stand_in}"] if config.stand_in else [])
    if name == "hold":
        return lambda: HoldStill(backend.layout), {"action": "the first measured state, clipped to the limits"}, []
    raise ValueError(name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default=PICK_LIFT, help=f"the task, by its folder name under gym/config/tasks (default {PICK_LIFT})")
    parser.add_argument("--policy", choices=("expert", "hold"), required=True)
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

    task, gate = load_task(args.task), load_gate(args.task)
    scenario_set = load_scenarios(scenario_path(task.name, args.split), scene=load_scene(task.scene))   # refuses a set from another scene
    backend = open_backend()   # rendering off: neither policy here uses images. A policy that does needs TempMujocoBackend()
    make_policy, settings, stand_ins = policy_for(args.policy, backend, task)
    scenarios = scenario_set.scenarios[:args.count]
    started = time.monotonic()

    def progress(row):
        result = "invalid" if row.outcome is None else ("success" if row.outcome.success else row.outcome.failure)
        print(f"{row.scenario}: {result}  ({time.monotonic() - started:.0f} s)", file=sys.stderr, flush=True)

    report = evaluate(backend, make_policy, scenario_set, task, backend.layout, gate, args.policy, policy_settings=settings,
                      extra_stand_ins=stand_ins, scenarios=scenarios, on_episode=progress)
    report.manifest["images_rendered"] = False
    backend.close()
    report.write(args.out)
    summary = report.summary()
    low, high = summary["success_interval_95"]
    print(f"{args.policy} on {summary['scenario_set']} ({summary['distribution']}): {summary['successes']}/{summary['episodes']} "
          f"succeeded, 95 % Wilson [{low:.3f}, {high:.3f}]; failures {summary['failures']}; "
          f"collisions {summary['prohibited_collisions']['total']}, limit violations {summary['joint_limit_violations']['total']}, "
          f"invalid {len(summary['invalid'])}")
    print(f"verdict: {summary['verdict']}" + (f" ({'; '.join(summary['reasons'])})" if summary["reasons"] else ""))
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
