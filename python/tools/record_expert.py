"""Record expert episodes as a C9 dataset (RC2-AG03): LeRobot 0.6.1 plus one C9 sidecar per episode, written while each one runs.

    OA_INTERFACES_ROOT=<openamrobot-interfaces checkout> PYTHONPATH=. python tools/record_expert.py --split train --count 10 \\
        --out ../outputs/expert_c9 [--render fast] [--backend MODULE:CLASS [--backend-arg NAME=JSON ...]]

Needs MuJoCo, the pinned robot, LeRobot (extra `lerobot`, Python >= 3.12) and the C9 schema (openamrobot-interfaces at
`c9_writer.INTERFACES_COMMIT`). One process. An episode is accepted when the task succeeds with no prohibited collision and no
joint-limit violation (the AG03 criteria in #14); any other episode is left out of the dataset and listed with its reason in
meta/openamrobot/rejected.json. The Gym's run manifest goes to meta/openamrobot/gym_manifest.json. Never runs on test.

Any Backend will do (`--backend`, default the temporary one). The expert's IK needs a MuJoCo backend's `model` and `data`. The
robot-configuration artifact is read from the pinned scene and robot files, not asked of the backend, and must hash to the
backend's `model_sha256`.
"""

import argparse
import hashlib
import importlib
import json
import pathlib
import subprocess
import time
from dataclasses import asdict

from oa_embodied_ai.gym.backends.mujoco_ik import MujocoIk
from oa_embodied_ai.gym.backends.mujoco_temp import RENDER_MODES, hashed_model_bytes, scene_path
from oa_embodied_ai.gym.c9_writer import (INTERFACES_COMMIT, LEROBOT_RELEASE_PIN, C9Writer, EpisodeEvidence, interfaces_root,
                                          load_c9_schema)
from oa_embodied_ai.gym.expert import ScriptedExpert, load_expert_config
from oa_embodied_ai.gym.interfaces import SimulationError
from oa_embodied_ai.gym.manifest import build_manifest, embodied_ai_commit, load_scene
from oa_embodied_ai.gym.rollout import run_episode
from oa_embodied_ai.gym.scenarios import load_scenarios, scenario_path
from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.task import evaluate_episode, load_task

TASK = load_task(PICK_LIFT)


def _commit(value: str):
    """A 40-hex commit for C9's software record, else None (a dirty or unknown checkout)."""
    return value if len(value) == 40 and all(c in "0123456789abcdef" for c in value) else None


def _git_head(path: pathlib.Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _release_pin():
    """The project's LeRobot pin if the installed LeRobot is that release (an installed release has no commit of its own)."""
    import lerobot

    return LEROBOT_RELEASE_PIN if lerobot.__version__ == LEROBOT_RELEASE_PIN["release"] else None


def software(backend_info: dict) -> list:
    import lerobot
    import mujoco

    ours, interfaces = embodied_ai_commit(), _git_head(interfaces_root())
    upper = backend_info["upperbody_sw"]
    return [
        {"name": "openamrobot-embodied-ai", "version": ours, "commit": _commit(ours), "repository": "openAMRobot/openamrobot-embodied-ai"},
        {"name": "openamr-upperbody-sw", "version": "source-commit, patches " + ",".join(upper["patches"]) if upper["patches"] else "source-commit",
         "commit": _commit(upper["commit"]), "repository": upper["repository"]},
        {"name": "openamrobot-interfaces", "version": "C9 schema", "commit": _commit(interfaces),
         "repository": "openAMRobot/openamrobot-interfaces"},
        {"name": "mujoco", "version": mujoco.__version__, "commit": None, "repository": "https://github.com/google-deepmind/mujoco"},
        {"name": "lerobot", "version": lerobot.__version__, "commit": _release_pin()["commit"] if _release_pin() else None,
         "repository": "https://github.com/huggingface/lerobot"},
    ]


DEFAULT_BACKEND = "oa_embodied_ai.gym.backends.mujoco_temp:TempMujocoBackend"


def make_backend(spec: str, render, arguments):
    """The backend class named MODULE:CLASS, built with the given keyword arguments; `render` only if chosen (the temporary
    backend's option)."""
    module, _, name = spec.partition(":")
    kwargs = dict(arguments)
    if render is not None:
        kwargs["render"] = render
    return getattr(importlib.import_module(module), name)(**kwargs)


def model_bytes(info) -> bytes:
    """The bytes the backend's `model_sha256` is the hash of, read from the pinned scene and robot files, so no backend method is
    needed: the scene file and the robot file it includes, joined, without XML comments, as both the temporary backend
    (`hashed_model_bytes`) and AG02's (`model_hash`) hash them. Refuses if they are not the model the backend loaded."""
    data = hashed_model_bytes(scene_path(), load_scene())
    found = hashlib.sha256(data).hexdigest()
    if found != info.get("model_sha256"):
        raise SystemExit(f"the scene and robot files hash to {found}, the backend's model_sha256 is {info.get('model_sha256')}: "
                         "not recording")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--count", type=int, help="only the first COUNT scenarios")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="the dataset folder; must not exist")
    parser.add_argument("--backend", default=DEFAULT_BACKEND, help="MODULE:CLASS of the Backend to record on")
    parser.add_argument("--backend-arg", action="append", default=[], metavar="NAME=JSON",
                        help="a keyword argument for the backend, e.g. allow_unlocked=true")
    parser.add_argument("--render", choices=sorted(RENDER_MODES), help="the temporary backend's render mode (RENDER_MODES in "
                                                                       "backends/mujoco_temp.py); default the model's")
    parser.add_argument("--dataset-id", default=f"openamrobot/gym-{PICK_LIFT}-expert")
    parser.add_argument("--dummy-calibration", action="store_true",
                        help="dummy run only: write the placeholder calibration residual (c9_writer.DUMMY_CALIBRATION_RESIDUAL), "
                             "marked measured but not measured, so the C10 dummy run can pass; listed as a stand-in in the manifest")
    args = parser.parse_args()

    schema = load_c9_schema()
    interfaces = _git_head(interfaces_root())
    if interfaces != INTERFACES_COMMIT:
        print(f"note: openamrobot-interfaces is at {interfaces}, CI pins {INTERFACES_COMMIT}")
    scenario_set = load_scenarios(scenario_path(TASK.name, args.split))
    scenarios = scenario_set.scenarios[:args.count]
    arguments = {}
    for item in args.backend_arg:
        name, _, value = item.partition("=")
        arguments[name] = json.loads(value)
    config, backend = load_expert_config(), make_backend(args.backend, args.render, arguments)
    backend.reset(scenarios[0])
    info = backend.describe()
    manifest = build_manifest(load_scene(), backend.layout, backend.cameras, TASK, backend=type(backend).__name__,
                              scenario_sets=[scenario_set], backend_info=info,
                              extra_stand_ins=([f"expert: {config.stand_in}"] if config.stand_in else [])
                              + (["camera calibration residual: gym-dummy-run placeholder, nothing measured"]
                                 if args.dummy_calibration else []))
    ours = embodied_ai_commit()
    writer = C9Writer(args.out, layout=backend.layout, cameras=backend.cameras, instruction=TASK.instruction,
                      dataset_id=args.dataset_id, dataset_revision=f"{args.split}-{ours[:12]}", backend=info,
                      software=software(info), schema=schema, robot_configuration=model_bytes(info),
                      release_pin=_release_pin(), dummy_calibration=args.dummy_calibration)
    expert = ScriptedExpert(backend.layout, MujocoIk(backend), config)

    started = time.perf_counter()
    for number, scenario in enumerate(scenarios, 1):
        episode_id = f"{TASK.name}-{args.split}-{scenario.id}"
        try:
            # describe() per frame gives the camera and root poses a later calibration needs (c9_writer.POSES_FORMAT)
            records = run_episode(backend, expert, scenario, TASK,
                                  on_step=lambda obs, action: writer.on_step(obs, action, backend.describe())).records
        except SimulationError as error:
            writer.end_episode(EpisodeEvidence(episode_id, "aborted", f"invalid: {error}", {"scenario": scenario.id}), accept=False)
            continue
        outcome = evaluate_episode(records, backend.layout, TASK, scenario)
        accept = outcome.success and not outcome.prohibited_collisions and not outcome.joint_limit_violations
        if accept:
            reason = f"success: lifted {TASK.lift_height_m} m and held {TASK.hold_s} s"
        else:
            reason = "; ".join(filter(None, [outcome.failure or ("succeeded" if outcome.success else "failed"),
                                             f"{len(outcome.prohibited_collisions)} prohibited collisions" if outcome.prohibited_collisions else "",
                                             f"{len(outcome.joint_limit_violations)} joint-limit violations" if outcome.joint_limit_violations else "",
                                             f"plan error: {expert.plan_error}" if expert.plan_error else ""]))
        detail = {"scenario": scenario.id, "seed": scenario.seed, "steps": len(records), "clipped_actions": outcome.clipped_actions}
        writer.end_episode(EpisodeEvidence(episode_id, "success" if outcome.success else "failure", reason, detail), accept=accept)
        print(f"{number}/{len(scenarios)} {scenario.id}: {'accepted' if accept else 'rejected: ' + reason} "
              f"({time.perf_counter() - started:.0f} s)", flush=True)
    writer.finalize()
    backend.close()

    manifest.update(expert=asdict(config), images_rendered=True, render=args.render, scenarios_run=len(scenarios),
                    accepted=writer.accepted, rejected=len(writer.rejected), seconds=round(time.perf_counter() - started, 1))
    path = args.out / "meta" / "openamrobot" / "gym_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(f"{writer.accepted} accepted, {len(writer.rejected)} rejected, {manifest['seconds']} s; dataset at {args.out}")


if __name__ == "__main__":
    main()
