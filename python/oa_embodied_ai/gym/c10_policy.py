"""Build the policy file C10 (#5 `oa-c10-check --policy`) checks a Gym dataset against.

C10's checks are fixed code; every value they compare against comes from the policy. This module assembles it from three kinds
of input, so that nothing is typed twice:

- read from the dataset: the joint layout and its limits (`meta/openamrobot/gym_manifest.json`, the pin the data was recorded
  with), the identity (`meta/info.json`, the sidecars), the artifacts (`meta/openamrobot/artifacts.json`, written by c9_writer),
  the action semantics (the sidecars);
- the project's LeRobot pin (`c9_writer.LEROBOT_RELEASE_PIN`) and C9's profile (`c9_writer.feature_dimensions`);
- values: `config/c10/<source>.yaml` and the task's `max_still_s`, each with owner and basis. An experiment may choose other
  values (`chosen`, with a reason); the policy's `id` and `evidence` and its `openamrobot_values` record which values were
  defaults and which were chosen, by whom and why. The files are not edited for an experiment.

`approved: true` is set because #5 reads the values only when it is (#5 test fixture: "``approved`` is only the checker input
flag"). It is not an approval: `evidence` says the values are not reviewed. Accepting a dataset checked with them is the
dataset release owner's decision (#5 docs/c10/README.md: "the tool cannot grant or authenticate human approval").
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from typing import Any, Dict, List, Mapping, Optional

from oa_embodied_ai.gym.c9_writer import (ARTIFACTS_FILE, C9_CAMERAS, DUMMY_CALIBRATION_RESIDUAL, FEATURE_PROFILE, LEROBOT_RELEASE_PIN,
                                          SIDECAR_DIR, SOURCE_PROFILE, c9_vector, feature_dimensions)
from oa_embodied_ai.gym.spec import CONFIG_DIR, TASKS_DIR, Joint, JointLayout, choice, load_yaml

VALUES_DIR = CONFIG_DIR / "c10"
DEFAULT_SOURCE = "mujoco-sim"
MANIFEST_FILE = "meta/openamrobot/gym_manifest.json"
TASK_VALUES = ("max_still_s",)
POLICY_ARTIFACT_KINDS = ("robot_configuration", "stream_configuration", "calibration")


def min_fps(fps: float) -> float:
    """`rate_rounded_to_ns`: the rate when every period is rounded up to a whole nanosecond (config/c10/mujoco-sim.yaml)."""
    return 1e9 / math.ceil(1e9 / fps)


def max_identical_run(max_still_s: float, fps: float) -> int:
    """Frames of one still pose: the frame where it stops plus one per step (task.yaml `max_still_s`)."""
    return math.ceil(max_still_s * fps) + 1


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_values(source: str, task: str, chosen: Optional[Mapping[str, Any]] = None, reason: str = "",
                   by: str = "") -> Dict[str, dict]:
    """Every value this policy uses, with where it came from: the file's default (and its owner) or a choice for this experiment."""
    values_path, task_path = VALUES_DIR / f"{source}.yaml", TASKS_DIR / task / "task.yaml"
    values, task_data = load_yaml(values_path), load_yaml(task_path)
    resolved: Dict[str, dict] = {}
    for key in values["choices"]:
        resolved[key] = {"value": choice(values, key), "from": f"default: gym/config/c10/{source}.yaml",
                         "owner": values["choices"][key]["owner"]}
    for key in TASK_VALUES:
        resolved[key] = {"value": choice(task_data, key), "from": f"default: gym/config/tasks/{task}/task.yaml",
                         "owner": task_data["choices"][key]["owner"]}
    for key, value in (chosen or {}).items():
        if key not in resolved:
            raise ValueError(f"unknown value {key!r}; values are {sorted(resolved)}")
        if not reason.strip():
            raise ValueError(f"{key} is chosen for this experiment: give the reason")
        resolved[key] = {"value": value, "from": "chosen for this experiment", "by": by or "not given", "reason": reason,
                         "default": resolved[key]["value"]}
    return resolved


def _layout(manifest: Mapping[str, Any]) -> JointLayout:
    recorded = manifest["joint_layout"]
    joints = tuple(Joint(**{k: v for k, v in j.items() if k != "unit"}) for j in recorded["joints"])
    return JointLayout(profile=recorded["profile"], rate_hz=float(manifest["action_rate_hz"]), joints=joints)


def action_bounds(layout: JointLayout) -> Dict[str, dict]:
    """The model's joint limits, which every recorded action is clipped to, converted exactly as c9_writer converts actions
    (degrees, float32), so that a clipped action at a limit is inside the bound."""
    lower = c9_vector([j.lower for j in layout.joints], layout)
    upper = c9_vector([j.upper for j in layout.joints], layout)
    names = [d["name"] for d in feature_dimensions()["action"]]
    return {name: {"min": float(lo), "max": float(hi), "unit": "degree"} for name, lo, hi in zip(names, lower, upper)}


def read_dataset(root: pathlib.Path) -> dict:
    sidecars = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / SIDECAR_DIR).glob("episode-*.json"))]
    if not sidecars:
        raise FileNotFoundError(f"{root / SIDECAR_DIR}: no sidecars")
    return {"info": json.loads((root / "meta" / "info.json").read_text(encoding="utf-8")),
            "manifest": json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8")),
            "artifacts": json.loads((root / ARTIFACTS_FILE).read_text(encoding="utf-8")),
            "sidecars": sidecars}


def build_policy(root: pathlib.Path, *, source: str = DEFAULT_SOURCE, chosen: Optional[Mapping[str, Any]] = None,
                 reason: str = "", by: str = "", label: str = "gym-dummy-run") -> dict:
    root = pathlib.Path(root)
    data = read_dataset(root)
    info, manifest, sidecars = data["info"], data["manifest"], data["sidecars"]
    task = manifest["task"]["name"]
    values = resolve_values(source, task, chosen, reason, by)
    value = {key: entry["value"] for key, entry in values.items()}
    fps = float(info["fps"])
    first = sidecars[0]["openamrobot"]

    files = {f"gym/config/c10/{source}.yaml": _sha256_file(VALUES_DIR / f"{source}.yaml"),
             f"gym/config/tasks/{task}/task.yaml": _sha256_file(TASKS_DIR / task / "task.yaml")}
    chosen_text = "; ".join(f"{k} = {json.dumps(e['value'])} (by {e['by']}: {e['reason']})" for k, e in values.items()
                            if e["from"].startswith("chosen")) or "none"
    stamp = hashlib.sha256(json.dumps({"files": files, "values": value}, sort_keys=True).encode()).hexdigest()[:12]

    quality = dict(value["stream_quality"])
    if quality.get("min_fps") == "rate_rounded_to_ns":
        quality["min_fps"] = min_fps(fps)
    semantics = {k: first["action_semantics"][k] for k in ("values", "timestamp", "observation_relationship")}
    profile_artifact = [a for a in data["artifacts"] if a["kind"] == "source_profile"]
    pin = first["provenance"]["lerobot_compatibility"]["validated_release_pin"]

    policy: Dict[str, Any] = {
        "id": f"{label}/{source}/{task}/{stamp}",
        "evidence": (f"{label}: values not reviewed; approved is set only as the C10 checker input flag. Values from "
                     + ", ".join(f"{p} (sha256 {h[:12]})" for p, h in files.items())
                     + f"; chosen for this experiment: {chosen_text}. Action bounds, profile, identity, artifacts and "
                       f"release pin read from the dataset and the code, not typed."),
        "approved": True,
        "profiles": {key: {"profile": FEATURE_PROFILE, "dimensions": dims, "reference_frame": None}
                     for key, dims in feature_dimensions().items()},
        "action_bounds": action_bounds(_layout(manifest)),
        "synchronization": {"max_skew_ns": value["max_skew_ns"]},
        "action_latency": dict(value["action_latency_ns"], **semantics),
        "stream_quality": {name: dict(quality) for name in first["streams"]},
        "video_content": {c9: {"max_identical_run": max_identical_run(value["max_still_s"], fps)} for c9, _, _ in C9_CAMERAS},
        "calibration": {c9: dict({k: DUMMY_CALIBRATION_RESIDUAL[k] for k in ("unit", "name", "statistic", "method")},
                                 max_value=float(value["calibration"]["max_value"])) for c9, _, _ in C9_CAMERAS},
        "artifacts": [{k: v for k, v in a.items() if k != "what"} for a in data["artifacts"] if a["kind"] in POLICY_ARTIFACT_KINDS],
        "native_identity": {
            "evidence": "episode ids from the sidecars the recorder wrote (tools/record_expert.py); LeRobot stores none",
            "dataset_id": info["dataset_id"], "dataset_revision": info["dataset_revision"],
            "episode_ids": {str(s["native_lerobot"]["episode_index"]): s["native_lerobot"]["episode_id"] for s in sidecars},
        },
        "openamrobot_values": values,
    }
    if profile_artifact:
        policy["source_profile"] = {"id": profile_artifact[0]["id"],
                                    "artifact": {"path": profile_artifact[0]["path"], "sha256": profile_artifact[0]["sha256"]}}
    if pin is not None and pin == LEROBOT_RELEASE_PIN:
        policy["release"] = {"pin": dict(LEROBOT_RELEASE_PIN), "version": LEROBOT_RELEASE_PIN["release"],
                             "commit": LEROBOT_RELEASE_PIN["commit"]}
    return policy


def chosen_values(pairs: List[str]) -> Dict[str, Any]:
    """`NAME=JSON` pairs from the command line, e.g. `max_still_s=2.5`."""
    out: Dict[str, Any] = {}
    for pair in pairs:
        name, _, text = pair.partition("=")
        if not name or not text:
            raise ValueError(f"{pair!r}: write NAME=VALUE")
        out[name] = json.loads(text)
    return out
