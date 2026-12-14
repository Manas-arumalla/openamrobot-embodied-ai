"""Run manifest: everything needed to reproduce or judge a recording or an evaluation, including which stand-ins were used."""

from __future__ import annotations

import pathlib
import subprocess
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from oa_embodied_ai.gym.gate import Gate
from oa_embodied_ai.gym.scenarios import ScenarioSet, scene_label
from oa_embodied_ai.gym.spec import (DEFAULT_SCENE, ROBOTS_DIR, CameraMap, JointLayout, load_conventions, load_yaml, pinned_text,
                                     pinned_yaml, robot_dir, scene_path)
from oa_embodied_ai.gym.task import TaskSpec

MANIFEST_VERSION = 1
# Target dataset format: LeRobot 0.6.1, the release C9 was checked against and the one the converter and C11 training pin. It writes dataset format
# v3.0. Used by the exporter; recorded here so a run says what it targets.
LEROBOT_VERSION = "0.6.1"
DATASET_FORMAT = "v3.0"
# 09_VIRTUAL_AI_GYM.md, section 1.
EVIDENCE = "development evidence (L1 unit tests, L2 simulation); never physical, safety or release acceptance"
DATA_ORIGIN = "simulation"   # machine-readable, for the exporter and C10: PR #5's C10 reads a conversion origin "simulation" or "synthetic"
SCENE_KEYS = ("repository", "commit", "configuration", "expansion_sha256", "model_sha256", "mujoco_version", "scene_file", "robot_file", "build")

REQUIRED = ("manifest_version", "evidence", "data_origin", "scene", "joint_layout", "cameras", "task", "units", "conventions", "action_rate_hz", "dataset",
            "licences", "scenarios", "backend_info", "embodied_ai_commit", "stand_ins")


SCENE_FILE_KEYS = ("name", "robot", "model_sha256", "scene_file", "build", "licences")
LEROBOT_LICENCE = {"licence": "Apache-2.0", "source": "https://github.com/huggingface/lerobot", "revision": f"v{LEROBOT_VERSION}"}
ROBOT_FILE_KEYS = ("name", "repository", "commit", "configuration", "expansion_sha256", "robot_file", "build", "licences")


def _pin(path: pathlib.Path, keys: Sequence[str]) -> dict:
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    data = load_yaml(path)
    for key in keys:
        if not data.get(key):
            raise ValueError(f"{path}: missing {key}")
    for name, entry in data["licences"].items():
        if not isinstance(entry, dict) or not all(entry.get(key) for key in ("licence", "source")):
            raise ValueError(f"{path}: {name} needs a licence and a source")
    return data


def load_scene(scene: Union[str, pathlib.Path] = DEFAULT_SCENE, robots: pathlib.Path = ROBOTS_DIR) -> dict:
    """The scene with the pin of the robot it is built from, as one dict: `config/scenes/<scene>.yaml` (or a scene file path) plus
    `config/robots/<robot>/robot.yaml`. The scene has no pin of its own: repository, commit and patches are the robot's."""
    path = scene if isinstance(scene, pathlib.Path) else scene_path(scene)
    data = _pin(path, SCENE_FILE_KEYS)
    robot_path = robot_dir(data["robot"], robots) / "robot.yaml"
    robot = _pin(robot_path, ROBOT_FILE_KEYS)
    if len(str(robot["commit"])) != 40:
        raise ValueError(f"{robot_path}: commit must be a full 40-character SHA")
    own = [key for key in ("repository", "commit", "patches") if key in data]
    if own:
        raise ValueError(f"{path}: {own} belong to the robot pin ({robot_path}); the scene is built from it")
    merged = {**{k: v for k, v in robot.items() if k not in ("name", "schema_version", "reads", "choices")}, **data}
    merged["build"] = list(robot["build"]) + list(data["build"])          # generate the robot, then compose the scene
    if data.get("mujoco_requirements"):       # the version the pinned repository installs, not a copy of it
        merged["mujoco_version"] = _required_version(pinned_text(data["mujoco_requirements"], robot), "mujoco")
    if not merged.get("mujoco_version"):
        raise ValueError(f"{path}: needs mujoco_version or mujoco_requirements")
    merged["licences"] = _with_revisions({**robot["licences"], **data["licences"]}, robot, merged["mujoco_version"])
    merged["stand_in"] = " ".join(text for text in (data.get("stand_in", ""), robot.get("stand_in", "")) if text).strip()
    for entry in data.get("same_pin_builds", []):
        if not isinstance(entry, dict) or not all(entry.get(key) for key in SAME_PIN_BUILD_KEYS):
            raise ValueError(f"{path}: each same_pin_builds entry needs {', '.join(SAME_PIN_BUILD_KEYS)}")
    return merged


SAME_PIN_BUILD_KEYS = ("sha256", "built_on", "differs_by", "checked")


def accepted_model_hashes(scene: Mapping) -> Dict[str, str]:
    """The model hashes a backend accepts for this scene: the pin's `model_sha256` and each documented build of the same pin on
    another OS (`same_pin_builds`), with where each is built. Scenario files and manifests record `model_sha256`, not these."""
    accepted = {scene["model_sha256"]: "the pin"}
    accepted.update({entry["sha256"]: entry["built_on"] for entry in scene.get("same_pin_builds", [])})
    return accepted


def _required_version(requirements: str, package: str) -> str:
    for line in requirements.splitlines():
        name, _, version = line.split("#")[0].strip().partition("==")
        if name.strip().lower() == package:
            return version.strip()
    raise ValueError(f"no exact {package}== line in the requirements file")


def _with_revisions(licences: Mapping[str, dict], robot: dict, mujoco_version: str) -> Dict[str, dict]:
    """Each licence entry with its revision: given, or the pinned commit (with patches) for the pinned repository itself, or an
    `upstream_pin` key of the robot's `upstream_pins_file`, or the commit of a `sim_pin` key of its `sim_pins_file`, or the MuJoCo
    version."""
    upstream = sim = None
    found = {}
    for name, entry in licences.items():
        entry = dict(entry)
        if entry.get("upstream_pin"):
            upstream = upstream or pinned_yaml(robot["upstream_pins_file"], robot)["pins"]
            entry["revision"] = upstream[entry.pop("upstream_pin")]
        elif entry.get("sim_pin"):
            sim = sim or pinned_yaml(robot["sim_pins_file"], robot)
            entry["revision"] = sim[entry.pop("sim_pin")]["commit"]
        elif not entry.get("revision") and entry["source"].rstrip("/").endswith(robot["repository"]):
            patches = [f"{p['commit']} (#{p['pr']})" for p in robot.get("patches") or ()]
            entry["revision"] = robot["commit"] + (" with " + ", ".join(patches) + " applied" if patches else "")
        elif not entry.get("revision") and name == "mujoco":
            entry["revision"] = mujoco_version
        if not entry.get("revision"):
            raise ValueError(f"licence {name} has no revision")
        found[name] = entry
    return found


def embodied_ai_commit() -> str:
    """The commit this package runs from, with `-dirty` if the checkout has changes; `unknown` outside its own git checkout."""
    here = pathlib.Path(__file__).resolve().parent

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        # An installed copy can sit inside some other project's repository: that commit would be wrong.
        if pathlib.Path(git("rev-parse", "--show-toplevel")).resolve() / "python" / "oa_embodied_ai" / "gym" != here:
            return "unknown"
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def stand_ins(scene: dict, layout: JointLayout, cameras: CameraMap, task: TaskSpec) -> List[str]:
    """Labels for every input that is still a stand-in, so reports say so instead of hiding it."""
    labels = []
    if scene.get("stand_in"):
        labels.append(f"scene: {scene['stand_in']}")
    if layout.stand_in:
        labels.append(f"joint layout: {layout.stand_in}")
    if not cameras.calibrated:
        sources = sorted({c.calibration_source for c in cameras.cameras})
        labels.append(f"cameras: calibration from {', '.join(sources)}, not calibrated")
    if cameras.stand_in:
        labels.append(f"cameras: {cameras.stand_in}")
    if task.stand_in:
        labels.append(f"task: {task.stand_in}")
    return labels


def build_manifest(scene: dict, layout: JointLayout, cameras: CameraMap, task: TaskSpec, gate: Optional[Gate] = None,
                   backend: str = "", extra_stand_ins: Optional[List[str]] = None,
                   scenario_sets: Sequence[ScenarioSet] = (), backend_info: Optional[Mapping[str, Any]] = None) -> Dict:
    """`backend_info` is `Backend.describe()`; `scenario_sets` are the scenario files the run used.

    Two of its keys are used here: `stand_in` (the backend itself is one) and `camera_extrinsics` (by camera key)."""
    scenario_labels = [label for label in (scene_label(s, scene) for s in scenario_sets) if label]   # refuses a set from another scene
    info = dict(backend_info or {})
    extrinsics = info.pop("camera_extrinsics", {})
    if not isinstance(info.get("stand_in", False), bool):
        raise ValueError(f"backend_info stand_in must be a bool, not {info['stand_in']!r} (the reason goes in stand_in_reason)")
    backend_stand_in = [f"backend: {info.get('stand_in_reason') or 'a stand-in'}"] if info.get("stand_in") else []
    conventions = asdict(load_conventions())
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "evidence": EVIDENCE,
        "data_origin": DATA_ORIGIN,
        "scene": {"name": scene["name"], "robot": scene["robot"], **{k: scene[k] for k in SCENE_KEYS}},
        "licences": {**scene["licences"], "lerobot": dict(LEROBOT_LICENCE)},
        "backend": backend,
        "backend_info": info,
        "embodied_ai_commit": embodied_ai_commit(),
        "scenarios": [{"name": s.name, "split": s.split, "count": len(s.scenarios), "sha256": s.sha256,
                       "scene": s.scene or "not recorded"} for s in scenario_sets],
        "joint_layout": {"profile": layout.profile, "source": layout.source, "dimensions": list(layout.dimensions),
                         "lower": layout.lower.tolist(), "upper": layout.upper.tolist(),
                         "joints": [dict(asdict(j), unit=conventions["units"]["joint_position"]) for j in layout.joints]},
        "cameras": [{"key": c.observation_key, "sim_name": c.sim_name, "width": c.width, "height": c.height,
                     "fovy_deg": c.fovy_deg, "calibration_source": c.calibration_source,
                     "intrinsics": c.intrinsics, "extrinsics": extrinsics.get(c.key)} for c in cameras.cameras],
        "task": {"name": task.name, "instruction": task.instruction, "scene": task.scene, "object_body": task.object_body, "lift_height_m": task.lift_height_m,
                 "hold_s": task.hold_s, "max_episode_s": task.max_episode_s,
                 "left_fingers": list(task.left_fingers), "right_fingers": list(task.right_fingers),
                 "collisions": {"environment": list(task.collisions.environment), "object": list(task.collisions.object),
                                "allowed": [list(pair) for pair in task.collisions.allowed]},
                 "joint_limit_tolerance_rad": dict(zip(layout.names, task.limit_tolerances(layout).tolist()))},
        "camera_map_source": cameras.source,
        "units": conventions["units"],
        "conventions": conventions,
        "action_rate_hz": layout.rate_hz,
        "dataset": {"lerobot_version": LEROBOT_VERSION, "format": DATASET_FORMAT},
        "stand_ins": stand_ins(scene, layout, cameras, task) + scenario_labels + backend_stand_in + list(extra_stand_ins or []),
    }
    if gate is not None:
        manifest["gate"] = {"heldout_episodes": gate.heldout_episodes, "min_success_rate": gate.min_success_rate,
                            "max_prohibited_collisions": gate.max_prohibited_collisions,
                            "max_joint_limit_violations": gate.max_joint_limit_violations, "status": gate.status}
    missing = [key for key in REQUIRED if key not in manifest]
    if missing:
        raise ValueError(f"manifest is missing {missing}")
    return manifest
