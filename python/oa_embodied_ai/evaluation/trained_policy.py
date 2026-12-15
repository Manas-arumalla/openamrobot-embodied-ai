"""A policy trained on a C9 dataset, run in the Gym (RC2-AG07).

A dataset the Gym records (`gym/c9_writer.py`) names joints and cameras as C9 does and stores positions in degrees; the Gym uses the
robot's names and radians. `check_trained_on` refuses a dataset whose policy features differ from what this backend records: image
keys and shapes, joint names and order, units, rate. `C9Policy` gives the trained policy each observation as a C9 frame and turns
its C9 action back into the Gym's. Loading a checkpoint is the training side's: the loader returns a `C9Actor`.

As in LeRobot 0.6.1: a policy's input features come from its dataset's `meta/info.json` (`make_policy(ds_meta=...)`), and the
environment's observation is mapped to them before the policy sees it (`make_env_pre_post_processors` in `lerobot_eval.py`).
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Protocol

import numpy as np

from oa_embodied_ai.gym.c9_writer import C9_JOINTS, c9_image_keys, c9_vector, feature_dimensions, lerobot_features
from oa_embodied_ai.gym.interfaces import Observation
from oa_embodied_ai.gym.spec import CameraMap, JointLayout

INFO = "meta/info.json"
SOURCE_PROFILE = "meta/openamrobot/artifacts/source-profile.json"   # C9 sidecar: units and meaning of each dimension
GYM_MANIFEST = "meta/openamrobot/gym_manifest.json"                 # only in datasets the Gym recorded


class C9Actor(Protocol):
    """A trained policy in C9's terms, as its dataset stores them."""

    def reset(self, seed: int) -> None:
        """Called once per episode: clear any queued actions (an action chunk) and history."""

    def act(self, frame: Mapping[str, Any]) -> np.ndarray:
        """`frame`: each C9 image key (`observation.images.head`, ...) with a uint8 height x width x 3 image, `observation.state`
        (16 float32, C9 order, degrees) and `task` (the instruction). Returns the action: 16 values, C9 order, degrees."""


@dataclass
class TrainedOn:
    """What a policy was trained on, read from its dataset's metadata."""

    path: pathlib.Path
    info: Dict[str, Any]
    info_sha256: str
    dimensions: Optional[Dict[str, List[dict]]]   # None if the dataset has no C9 source profile
    gym_manifest: Optional[Dict[str, Any]]

    def summary(self) -> Dict[str, Any]:
        """For the run manifest: which dataset, and which robot and scene it was recorded on (None if not recorded by the Gym)."""
        scene = (self.gym_manifest or {}).get("scene", {})
        return {"path": str(self.path), "info_sha256": self.info_sha256, "fps": self.info.get("fps"),
                "codebase_version": self.info.get("codebase_version"),
                "data_origin": (self.gym_manifest or {}).get("data_origin"),
                "model_sha256": scene.get("model_sha256"), "embodied_ai_commit": (self.gym_manifest or {}).get("embodied_ai_commit")}


def read_dataset(path: pathlib.Path) -> TrainedOn:
    path = pathlib.Path(path)
    info_bytes = (path / INFO).read_bytes()

    def optional(name):
        file = path / name
        return json.loads(file.read_text()) if file.exists() else None

    profile = optional(SOURCE_PROFILE)
    return TrainedOn(path, json.loads(info_bytes), "sha256:" + hashlib.sha256(info_bytes).hexdigest(),
                     None if profile is None else profile.get("dimensions"), optional(GYM_MANIFEST))


def trained_on_problems(trained: TrainedOn, layout: JointLayout, cameras: CameraMap) -> List[str]:
    """Every way the dataset's policy features differ from what this backend records. Empty if the policy can run here."""
    problems = []
    try:
        expected = lerobot_features(cameras)
        c9_vector(np.zeros(len(layout.names)), layout)   # the layout has C9's 16 joints
    except ValueError as error:
        return [f"this backend cannot be mapped to C9: {error}"]
    features = trained.info.get("features", {})
    for key, want in expected.items():
        have = features.get(key)
        if have is None:
            problems.append(f"{key}: not in the dataset")
            continue
        if have.get("dtype") != want["dtype"]:
            problems.append(f"{key}: dtype {have.get('dtype')} in the dataset, {want['dtype']} here")
        for field in ("shape", "names"):   # info.json stores lists; the writer's features may hold tuples
            if list(have.get(field) or []) != list(want[field]):
                problems.append(f"{key}: {field} {have.get(field)} in the dataset, {list(want[field])} here")
    extra = sorted(k for k in features if (k.startswith("observation.") or k == "action") and k not in expected)
    if extra:
        problems.append(f"policy features this backend does not give: {extra}")
    fps = trained.info.get("fps")
    if fps is None or float(fps) != float(layout.rate_hz):
        problems.append(f"rate: the dataset is at {fps} fps, the backend steps at {layout.rate_hz} Hz")
    if trained.dimensions is None:
        problems.append(f"units: not recorded ({SOURCE_PROFILE} is missing), so degrees cannot be assumed")
    else:
        for key, want in feature_dimensions().items():
            have = [(d.get("name"), d.get("unit")) for d in trained.dimensions.get(key, [])]
            if have != [(d["name"], d["unit"]) for d in want]:
                problems.append(f"{key}: names and units {have} in the dataset, {[(d['name'], d['unit']) for d in want]} here")
    return problems


def split_problems(trained: TrainedOn, split: str) -> List[str]:
    """Why the policy may have seen the scenarios of `split`; empty if it cannot have. A dataset the Gym recorded lists its
    scenario sets in its gym manifest, each with its split, and a split's seeds are disjoint from the others' (`gym.splits`).
    A dataset without a gym manifest was not recorded in the Gym, so it holds none of the Gym's scenarios."""
    if trained.gym_manifest is None:
        return []
    sets = trained.gym_manifest.get("scenarios")
    if not sets or any(not isinstance(each, dict) or each.get("split") is None for each in sets):
        return [f"scenarios: the split of each scenario set is not recorded in {GYM_MANIFEST}, so {split!r} cannot be shown "
                f"to be held out"]
    seen = [each.get("name") for each in sets if each["split"] == split]
    return [f"scenarios: the dataset was recorded on {split!r} scenarios ({', '.join(map(str, seen))}): they are not held out"
            ] if seen else []


def check_trained_on(trained: TrainedOn, layout: JointLayout, cameras: CameraMap, split: Optional[str] = None) -> None:
    """Raises ValueError, listing every difference, if the policy's dataset does not match this backend, or, given the split
    to be evaluated, if the dataset was recorded on it."""
    problems = trained_on_problems(trained, layout, cameras) + ([] if split is None else split_problems(trained, split))
    if problems:
        raise ValueError(f"policy trained on {trained.path} cannot run on this backend:\n  " + "\n  ".join(problems))


def gym_action(c9_action: np.ndarray, layout: JointLayout) -> np.ndarray:
    """C9's 16 values (degrees, C9 order) as a joint position target of the layout (radians, layout order). Inverse of c9_vector."""
    c9_action = np.asarray(c9_action, dtype=np.float64).reshape(-1)
    if c9_action.shape != (len(C9_JOINTS),):
        raise ValueError(f"the policy returned {c9_action.shape[0]} values, C9 has {len(C9_JOINTS)}")
    index = {name: i for i, name in enumerate(layout.names)}
    action = np.zeros(len(layout.names))
    for value, (robot, _) in zip(c9_action, C9_JOINTS):
        action[index[robot]] = math.radians(value)
    return action


class C9Policy:
    """A Gym `Policy` around a `C9Actor`. Never reads `observation.privileged`."""

    uses_privileged = False

    def __init__(self, actor: C9Actor, layout: JointLayout, cameras: CameraMap, instruction: str):
        self.actor, self.layout, self.instruction = actor, layout, instruction
        self.image_keys = c9_image_keys(cameras)   # C9 key -> Gym key

    def reset(self, seed: int) -> None:
        self.actor.reset(seed)

    def act(self, observation: Observation) -> np.ndarray:
        missing = [gym for gym in self.image_keys.values() if observation.images.get(gym) is None]
        if missing:
            raise ValueError(f"the backend rendered no {missing}: a trained policy needs every camera")
        frame = {c9: np.asarray(observation.images[gym]) for c9, gym in self.image_keys.items()}
        frame["observation.state"] = c9_vector(observation.state, self.layout)
        frame["task"] = self.instruction
        return gym_action(self.actor.act(frame), self.layout)
