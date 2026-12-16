"""Expert table with its controls (RC2-AG03): one row per scenario and policy, and a manifest next to it. Needs MuJoCo.

    PYTHONPATH=. python tools/expert_table.py --split val --out ../outputs/expert_val
        [--backend MODULE:CLASS [--backend-arg NAME=JSON ...]]

Policies: the expert; a replay of its recorded actions, which must give the same episode; and holding still, which must never
succeed. Exits with 1 if a control fails. Expert failures are results, not errors. Never runs on test. Any MuJoCo Backend will
do (`--backend`, default the temporary one), as in tools/record_expert.py; the expert's IK needs its `model` and `data`. A
backend that renders through `_render`, as the temporary one and AG02's do, renders no images here; the manifest says which.
"""

import argparse
import csv
import importlib
import json
import multiprocessing
import pathlib
from collections import Counter
from dataclasses import asdict

import numpy as np

from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.backends.mujoco_ik import MujocoIk
from oa_embodied_ai.gym.expert import ScriptedExpert, load_expert_config
from oa_embodied_ai.gym.interfaces import SimulationError
from oa_embodied_ai.gym.manifest import build_manifest, load_scene
from oa_embodied_ai.gym.rollout import run_episode
from oa_embodied_ai.gym.scenarios import load_scenarios, scenario_path
from oa_embodied_ai.gym.task import evaluate_episode, load_task

TASK = load_task(PICK_LIFT)
DEFAULT_BACKEND = "oa_embodied_ai.gym.backends.mujoco_temp:TempMujocoBackend"

FIELDS = ("scenario", "seed", "policy", "success", "failure", "plan_error", "collisions", "limit_violations", "steps_to_success",
          "duration_s", "clipped_actions", "same_as_expert")


class Replay:
    """Plays back recorded actions, without looking at anything."""

    def __init__(self, actions):
        self.actions = actions

    def reset(self, seed):
        self.step = 0

    def act(self, observation):
        action = self.actions[min(self.step, len(self.actions) - 1)]
        self.step += 1
        return action


class HoldStill:
    def __init__(self, layout):
        self.layout = layout

    def reset(self, seed):
        self.action = None

    def act(self, observation):
        if self.action is None:
            self.action = self.layout.clip(observation.state)
        return self.action


def open_backend(spec, arguments):
    """The backend class named MODULE:CLASS, built with the given keyword arguments. If it renders through `_render`, that is
    replaced by a no-op: no policy here uses images, and they take most of the time."""
    module, _, name = spec.partition(":")
    backend = getattr(importlib.import_module(module), name)(**arguments)
    if hasattr(backend, "_render"):
        backend._render = lambda name, height, width: None
    return backend


def start_worker(spec, arguments):
    global backend, expert
    backend = open_backend(spec, arguments)
    expert = ScriptedExpert(backend.layout, MujocoIk(backend))


def play(name, policy, scenario):
    row = dict.fromkeys(FIELDS, "")
    row.update(scenario=scenario.id, seed=scenario.seed, policy=name, success=False)
    try:
        records = run_episode(backend, policy, scenario, TASK).records
    except SimulationError as error:
        return dict(row, failure=f"invalid: {error}"), None
    outcome = evaluate_episode(records, backend.layout, TASK, scenario)
    row.update(success=outcome.success, failure=outcome.failure or "", collisions=len(outcome.prohibited_collisions),
               limit_violations=len(outcome.joint_limit_violations), steps_to_success=outcome.steps_to_success or "",
               duration_s=round(outcome.duration_s, 3), clipped_actions=outcome.clipped_actions)
    return row, records


def run(scenario):
    first, records = play("expert", expert, scenario)
    first["plan_error"] = expert.plan_error or ""
    rows = [first]
    if records is not None:
        replay, again = play("replay", Replay([r.action for r in records]), scenario)
        replay["same_as_expert"] = (again is not None and len(again) == len(records) and replay["failure"] == first["failure"]
                                    and all(np.array_equal(a.state, b.state) and a.task == b.task for a, b in zip(records, again)))
        rows.append(replay)
    rows.append(play("hold_still", HoldStill(backend.layout), scenario)[0])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--count", type=int, help="only the first COUNT scenarios")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="folder for table.csv and manifest.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--backend", default=DEFAULT_BACKEND, help="MODULE:CLASS of the Backend to run on")
    parser.add_argument("--backend-arg", action="append", default=[], metavar="NAME=JSON",
                        help="a keyword argument for the backend, e.g. allow_unlocked=true")
    args = parser.parse_args()
    arguments = {}
    for item in args.backend_arg:
        name, _, value = item.partition("=")
        arguments[name] = json.loads(value)

    scenario_set = load_scenarios(scenario_path(TASK.name, args.split))
    scenarios = scenario_set.scenarios[:args.count]
    config, backend = load_expert_config(), open_backend(args.backend, arguments)
    images_rendered = not hasattr(backend, "_render")
    backend.reset(scenarios[0])
    manifest = build_manifest(load_scene(), backend.layout, backend.cameras, TASK, backend=type(backend).__name__,
                              scenario_sets=[scenario_set], backend_info=backend.describe(),
                              extra_stand_ins=[f"expert: {config.stand_in}"] if config.stand_in else [])
    backend.close()
    # The settings and the commit are read before the run, so an edit during a long run can't end up in the manifest.
    with multiprocessing.get_context("spawn").Pool(args.workers, start_worker, (args.backend, arguments)) as pool:
        rows = [row for group in pool.imap(run, scenarios) for row in group]

    by_policy = {name: [r for r in rows if r["policy"] == name] for name in ("expert", "replay", "hold_still")}
    summary = {name: {"episodes": len(group), "success": sum(r["success"] for r in group),
                      "failures": dict(Counter(r["failure"] for r in group if r["failure"])),
                      "collisions": sum(r["collisions"] or 0 for r in group),
                      "limit_violations": sum(r["limit_violations"] or 0 for r in group),
                      "clipped_actions": sum(r["clipped_actions"] or 0 for r in group),
                      "longest_s": max((r["duration_s"] or 0 for r in group), default=0)} for name, group in by_policy.items()}
    controls = {"replay_identical": bool(by_policy["replay"]) and all(r["same_as_expert"] for r in by_policy["replay"]),
                "hold_still_never_succeeds": summary["hold_still"]["success"] == 0}
    manifest.update(expert=asdict(config), images_rendered=images_rendered, scenarios_run=len(scenarios), summary=summary,
                    controls=controls)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "table.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name, values in summary.items():
        print(f"{name}: {values}")
    print(f"controls: {controls}")
    return 0 if all(controls.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
