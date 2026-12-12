"""Write Gym episodes as a C9 dataset while they run: LeRobot 0.6.1 (dataset format v3.0) plus one C9 sidecar per episode.

C9 v1 is Proposed (openamrobot-interfaces `docs/c9-lerobot-dataset-contract.md`); this module follows it as it stands at
`INTERFACES_COMMIT`. Only this module uses C9's names and units (`left_joint_1.pos` in degrees, `observation.images.head`);
the Gym keeps the robot's names and radians. LeRobot is imported only when a writer is opened (extra `lerobot`, Python >= 3.12),
so the rest of the Gym stays free of it.

Accepted episodes go into the dataset. A rejected one is left out of it and listed with its reason in
`meta/openamrobot/rejected.json`: C11 training reads every episode of a dataset, and AG04 must keep the rejection reasons
(Gym spec, PB-GYM-03). LIBERO drops failed demonstrations the same way; robomimic keeps them behind a filter key instead.

The simulation fills C9's capture fields as the team's Gazebo C9 dataset does (upperbody-sw release
`dev-evidence-baseline1-c9-2026-11-19`): one simulated clock for every stream, camera `physical_id` = the simulated camera's name,
calibration from the simulation model with no measured residual, and the action timed by the loop that sent it, with no device time.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from oa_embodied_ai.gym.interfaces import Observation
from oa_embodied_ai.gym.spec import CameraMap, JointLayout

# The interfaces commit embodied-ai CI checks out (.github/workflows/ros2-jazzy.yml, INTERFACES_COMMIT). The C9 schema there is
# the same as on interfaces main (checked 11 Dec 2026).
INTERFACES_COMMIT = "87ab8a936c97ab55ee74b8988ca3d7659160ea6a"
SCHEMA_PATH = "schemas/json/c9-lerobot-dataset.schema.json"
SIDECAR_DIR = "meta/openamrobot/episodes"
REJECTED_FILE = "meta/openamrobot/rejected.json"
# The exact bytes behind every hash a sidecar declares (robot and stream configurations, the source profile), so that C10 can
# check the bytes and not only the hash (#5 `dataset_qa/episode.py` `verify_artifact`: dataset-relative paths, SHA-256 of the bytes).
ARTIFACT_DIR = "meta/openamrobot/artifacts"
ARTIFACTS_FILE = "meta/openamrobot/artifacts.json"
CONTRACT_VERSION = 1
FORMAT_VERSION = "v3.0"
# What a camera calibration measured later needs and only the run can give (C9 leaves the method to "the calibration producer",
# contract "Calibration, configuration, and provenance"): per frame, every camera's pose, the robot's root pose (the base has a free
# joint, so it can move) and the simulator's object and hand poses. One Parquet file per accepted episode, beside the sidecars; C9's
# objects are closed, so this is not in the sidecar, and it is not a LeRobot feature, so no policy reads it (interfaces.Observation:
# policy inputs never use `privileged`). Columns are described in POSES_FORMAT_FILE.
POSES_DIR = "meta/openamrobot/poses"
POSES_FORMAT_FILE = "meta/openamrobot/poses/format.json"
# Dummy run only (`C9Writer(dummy_calibration=True)`, `record_expert.py --dummy-calibration`): nothing is measured. #5's C10 passes a
# camera calibration only for a residual with `status: measured` (`dataset_qa/episode.py`), and C9's measured residual has no
# free-text field (`$defs/residual`, additionalProperties false), so `name` and `method` carry the label. Value 0 is a placeholder,
# not a result; the C10 values file (`config/c10/mujoco-sim.yaml`, `calibration`) accepts exactly this residual.
DUMMY_CALIBRATION_RESIDUAL = {
    "status": "measured", "name": "gym_dummy_run_not_measured", "value": 0.0, "unit": "pixel",
    "statistic": "none: placeholder, nothing measured",
    "method": "gym-dummy-run placeholder, not a measurement: written only so the C10 dummy run can pass (AG03, 12 Dec 2026)"}
NOT_MEASURED_RESIDUAL = {"status": "not_measured", "reason": "camera values from the simulation model; nothing to measure"}
POSES_FORMAT = {
    "file": "episode-{episode_index:06d}.parquet, one row per frame, frame_index as in the LeRobot data",
    "pose": "7 numbers: x, y, z in metres, then the quaternion w, x, y, z",
    "columns": {
        "frame_index": "the frame, as in the LeRobot data",
        "timestamp_ns": "the frame's time, as `selected_timestamp_ns` in the sidecar (simulated, from the first frame)",
        "root_pose": "the robot's root body in the world frame; null if the backend's describe() gives no `root_pose`",
        "camera.<C9 camera>": "the camera in the robot's root body, ROS optical frame (conventions.yaml `camera_frame`); null if "
                              "describe() gives no `camera_extrinsics`",
        "object.<name>": "a body of observation.privileged (the scenario's objects, eef_pose_left, eef_pose_right) in the world frame",
    },
}

# The LeRobot snapshot C9 was checked against (contract, "Native LeRobot binding"); the contract records it as not validated.
LEROBOT_BASELINE = {"release": "v0.6.1", "commit": "7e241bd630a3719a56157a497ce5d08f244784f1", "status": "inspected_not_validated"}
# rc.2's LeRobot pin, decided 11 Dec 2026 and posted on openamrobot-embodied-ai #14. `release` is spelled as the installed package
# reports it (`lerobot.__version__`), because C10 compares the two (#5 `episode.py`, C10_RELEASE). Tag v0.6.1 points at this
# commit (GitHub API, 11 Dec 2026).
LEROBOT_RELEASE_PIN = {"release": "0.6.1", "commit": "7e241bd630a3719a56157a497ce5d08f244784f1",
                       "evidence": "rc.2 pins LeRobot 0.6.1, dataset format v3.0 (openamrobot-embodied-ai #14, 11 Dec 2026); "
                                   "tag v0.6.1 is this commit"}

# C9's 16 position values, in its order and with its names (contract, "Native LeRobot binding": `left_joint_1.pos` ..
# `left_gripper.pos`, then the right arm, in degrees), against the robot's joint names. Matched by name, never by index.
C9_JOINTS: Tuple[Tuple[str, str], ...] = (
    *((f"openarm_left_joint{i}", f"left_joint_{i}.pos") for i in range(1, 8)),
    ("openarm_left_finger_joint1", "left_gripper.pos"),
    *((f"openarm_right_joint{i}", f"right_joint_{i}.pos") for i in range(1, 8)),
    ("openarm_right_finger_joint1", "right_gripper.pos"),
)
# Radians to degrees, one scale for every channel, as the C9 converter does (PR #6 `conversion/validation.py`). Signs and offsets
# against the real arm's motors are not checked: the grippers keep the model's convention (0 closed, right gripper opens negative).
UNIT_STAND_IN = "radians x 180/pi per joint; signs and zero offsets not checked against the real arm"

# C9's camera keys in the contract's order, the robot's camera for each, and C9's role (schema `cameraStream.role`).
C9_CAMERAS: Tuple[Tuple[str, str, str], ...] = (
    ("camera_wrist_left", "left_wrist_camera", "wrist_left"),
    ("camera_wrist_right", "right_wrist_camera", "wrist_right"),
    ("head", "head_camera", "head"),
    ("base", "base_camera", "base_navigation"),
)

# Where the data comes from: provenance `source_profile`, the source-profile artifact and the C10 policy id.
SOURCE_PROFILE = "openamrobot-gym-sim-v1"
# The profile of the 16-value state and action features: the joint names, order and units C11 loads (PR #5 `training/config.py`,
# docs/c10/robot-profile-compatibility-v1.md "Profile A"; the C9 valid example uses the same name). C11 refuses any other.
FEATURE_PROFILE = "lerobot-v0.6.1-bi-openarm-position"
TASK_INDEX = 0                  # one instruction per writer, so LeRobot gives it task index 0
CLOCK_DOMAIN = "gym.sim_time"   # the backend's simulated time, Observation.time_s
ENCODING = "rgb8"               # what every backend returns: uint8 RGB, height x width x 3 (interfaces.Observation)


def c9_vector(values: Sequence[float], layout: JointLayout) -> np.ndarray:
    """A state or action of the layout (radians, robot names) as C9's 16 values (degrees, C9 order)."""
    index = {name: i for i, name in enumerate(layout.names)}
    missing = [robot for robot, _ in C9_JOINTS if robot not in index]
    if missing or len(index) != len(C9_JOINTS):
        raise ValueError(f"layout {layout.profile} does not match C9's 16 joints: missing {missing}, {len(index)} joints")
    values = np.asarray(values, dtype=np.float64)
    return np.array([math.degrees(values[index[robot]]) for robot, _ in C9_JOINTS], dtype=np.float32)


def c9_image_keys(cameras: CameraMap) -> Dict[str, str]:
    """C9 image feature key -> the Gym's observation key, in C9's order."""
    gym = {c.key: c.observation_key for c in cameras.cameras}
    missing = [robot for _, robot, _ in C9_CAMERAS if robot not in gym]
    if missing:
        raise ValueError(f"camera map has no {missing}, which C9 requires")
    return {f"observation.images.{c9}": gym[robot] for c9, robot, _ in C9_CAMERAS}


def lerobot_features(cameras: CameraMap) -> Dict[str, dict]:
    """The native LeRobot features: four videos and two float32 vectors named as C9 names them."""
    names = [c9 for _, c9 in C9_JOINTS]
    features = {}
    for c9_key, gym_key in c9_image_keys(cameras).items():
        camera = _camera(cameras, gym_key)
        features[c9_key] = {"dtype": "video", "shape": camera.shape, "names": ["height", "width", "channels"]}
    features["observation.state"] = {"dtype": "float32", "shape": (len(names),), "names": names}
    features["action"] = {"dtype": "float32", "shape": (len(names),), "names": names}
    return features


def c9_frame(observation: Observation, action: np.ndarray, layout: JointLayout, cameras: CameraMap, instruction: str) -> Dict[str, Any]:
    """One `add_frame` input: the observation's images under C9 keys, state and action in degrees, and the task."""
    frame = {c9: np.asarray(observation.images[gym]) for c9, gym in c9_image_keys(cameras).items()}
    frame["observation.state"] = c9_vector(observation.state, layout)
    frame["action"] = c9_vector(action, layout)
    frame["task"] = instruction
    return frame


def canonical_bytes(value: Any) -> bytes:
    """The bytes a configuration is hashed and stored as."""
    return json.dumps(value, sort_keys=True, default=str).encode()


def sha256_of(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def feature_dimensions() -> Dict[str, List[dict]]:
    """The state and action dimensions C9 records: C9's names, in degrees, after the robot's joints (`C9_JOINTS`)."""
    names = [c9 for _, c9 in C9_JOINTS]
    return {"observation.state": [{"name": n, "unit": "degree", "meaning": "measured joint position (simulated)"} for n in names],
            "action": [{"name": n, "unit": "degree", "meaning": "commanded joint position, after clipping to the joint limits"}
                       for n in names]}


def interfaces_root() -> pathlib.Path:
    """The openamrobot-interfaces checkout: OA_INTERFACES_ROOT, else `external/openamrobot-interfaces`, as C10 (#5) finds it."""
    default = pathlib.Path(__file__).resolve().parents[3] / "external" / "openamrobot-interfaces"
    return pathlib.Path(os.environ.get("OA_INTERFACES_ROOT", default))


def load_c9_schema(root: Optional[pathlib.Path] = None) -> dict:
    path = (root or interfaces_root()) / SCHEMA_PATH
    if not path.is_file():
        raise FileNotFoundError(f"C9 schema not found at {path}: check out openamrobot-interfaces at {INTERFACES_COMMIT} "
                                f"and set OA_INTERFACES_ROOT")
    return json.loads(path.read_text(encoding="utf-8"))


def sidecar_problems(sidecar: Mapping, schema: Mapping) -> List[str]:
    import jsonschema

    validator = jsonschema.Draft202012Validator(schema)
    return [f"{'/'.join(map(str, e.absolute_path)) or '$'}: {e.message}" for e in validator.iter_errors(sidecar)]


@dataclass
class _Step:
    time_s: float
    poses: Dict[str, Optional[List[float]]] = field(default_factory=dict)   # POSES_FORMAT columns other than frame and time


def _frame_poses(observation: Observation, backend_state: Optional[Mapping[str, Any]]) -> Dict[str, Optional[List[float]]]:
    """The POSES_FORMAT columns of one frame: from the backend's describe() at the observation's state, and its privileged poses."""
    state = backend_state or {}
    extrinsics = state.get("camera_extrinsics") or {}
    root = state.get("root_pose")
    poses: Dict[str, Optional[List[float]]] = {"root_pose": [float(v) for v in root] if root is not None else None}
    for c9, robot, _ in C9_CAMERAS:
        camera = extrinsics.get(robot)
        poses[f"camera.{c9}"] = [float(v) for v in (*camera["position"], *camera["quaternion"])] if camera else None
    for name, pose in sorted(observation.privileged.items()):
        poses[f"object.{name}"] = [float(v) for v in pose]
    return poses


@dataclass
class EpisodeEvidence:
    """What the sidecar says about the run beyond the frames: who made it and how it ended."""
    episode_id: str
    status: str                      # C9 outcome: success, failure, aborted or unknown
    reason: str                      # why it ended; required by C9 also for success
    detail: Mapping[str, Any] = field(default_factory=dict)   # kept in rejected.json for a rejected episode


class C9Writer:
    """Turns the steps of each episode into LeRobot frames and a C9 sidecar. Use `on_step` as `run_episode`'s hook.

    `software` lists what made the data (name, version, 40-hex commit or None, repository), `backend` is the backend's `describe()`.
    `robot_configuration` is the bytes of the model the backend loaded, as it hashes them for `model_sha256`; without it the
    sidecar declares a hash of `backend` and no robot artifact is written. `release_pin` is the project's LeRobot pin
    (`LEROBOT_RELEASE_PIN`), given only when the recording runs that release.
    """

    def __init__(self, root: pathlib.Path, *, layout: JointLayout, cameras: CameraMap, instruction: str, dataset_id: str,
                 dataset_revision: str, backend: Mapping[str, Any], software: Sequence[Mapping[str, Any]], schema: Mapping,
                 robot_type: str = "openamrobot_bp000_sim", robot_configuration: Optional[bytes] = None,
                 release_pin: Optional[Mapping[str, str]] = None, dummy_calibration: bool = False) -> None:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.root = pathlib.Path(root)
        self.residual = dict(DUMMY_CALIBRATION_RESIDUAL if dummy_calibration else NOT_MEASURED_RESIDUAL)
        if self.root.exists():
            raise FileExistsError(f"{self.root} exists; a dataset is written once")
        self.layout, self.cameras, self.instruction = layout, cameras, instruction
        self.dataset_id, self.dataset_revision = dataset_id, dataset_revision
        self.backend, self.software, self.schema = dict(backend), [dict(s) for s in software], schema
        if not float(layout.rate_hz).is_integer():
            raise ValueError(f"LeRobot needs a whole-number fps; the layout's rate is {layout.rate_hz} Hz")
        self.fps = int(layout.rate_hz)
        self.release_pin = dict(release_pin) if release_pin else None
        self.dataset = LeRobotDataset.create(repo_id=dataset_id, fps=self.fps, features=lerobot_features(cameras),
                                             root=self.root, robot_type=robot_type, use_videos=True)
        self._steps: List[_Step] = []
        self.rejected: List[dict] = []
        self.accepted = 0
        self.configurations = self._configurations()
        self.robot_configuration_hash = sha256_bytes(robot_configuration) if robot_configuration is not None else sha256_of(self.backend)
        self.artifacts = self._write_artifacts(robot_configuration)

    def on_step(self, observation: Observation, action: np.ndarray, backend_state: Optional[Mapping[str, Any]] = None) -> None:
        """One frame. `backend_state` is the backend's describe() at this observation's state (run_episode calls on_step before
        step()), for the camera and root poses of POSES_FORMAT; without it those columns are null."""
        self.dataset.add_frame(c9_frame(observation, action, self.layout, self.cameras, self.instruction))
        self._steps.append(_Step(float(observation.time_s), _frame_poses(observation, backend_state)))

    def end_episode(self, evidence: EpisodeEvidence, accept: bool) -> Optional[pathlib.Path]:
        """Save the buffered episode with its sidecar if `accept`, else drop it and list it in rejected.json."""
        steps, self._steps = self._steps, []
        if not accept:
            self.dataset.clear_episode_buffer()
            self.rejected.append({"episode_id": evidence.episode_id, "status": evidence.status, "reason": evidence.reason,
                                  "frames": len(steps), **dict(evidence.detail)})
            return None
        if not steps:
            raise ValueError(f"{evidence.episode_id}: no frames to save")
        index = self.dataset.meta.total_episodes
        sidecar = self.sidecar(index, steps, evidence)
        problems = sidecar_problems(sidecar, self.schema)
        if problems:
            self.dataset.clear_episode_buffer()
            raise ValueError(f"{evidence.episode_id}: sidecar does not match C9: " + "; ".join(problems[:5]))
        self.dataset.save_episode()
        path = self.root / SIDECAR_DIR / f"episode-{index:06d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
        self._write_poses(index, steps)
        self.accepted += 1
        return path

    def _write_poses(self, index: int, steps: Sequence[_Step]) -> None:
        """POSES_FORMAT for one accepted episode."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        origin_ns = _ns(steps[0].time_s)
        columns: Dict[str, list] = {"frame_index": list(range(len(steps))), "timestamp_ns": [_ns(s.time_s) - origin_ns for s in steps]}
        for name in steps[0].poses:
            columns[name] = [s.poses.get(name) for s in steps]
        types = {"frame_index": pa.int64(), "timestamp_ns": pa.int64()}
        table = pa.table({k: pa.array(v, type=types.get(k, pa.list_(pa.float64(), 7))) for k, v in columns.items()})
        folder = self.root / POSES_DIR
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, folder / f"episode-{index:06d}.parquet")
        (self.root / POSES_FORMAT_FILE).write_text(json.dumps(POSES_FORMAT, indent=1), encoding="utf-8")

    def finalize(self) -> None:
        self.dataset.finalize()
        # LeRobot's info.json has no dataset identity; C10 binds each sidecar to it (C10_BINDING). As #6's converter does
        # (`conversion/native.py`).
        info_path = self.root / "meta" / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info.update(dataset_id=self.dataset_id, dataset_revision=self.dataset_revision)
        info_path.write_text(json.dumps(info, indent=4), encoding="utf-8")
        path = self.root / REJECTED_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"accepted": self.accepted, "rejected": self.rejected}, indent=1), encoding="utf-8")

    # the sidecar
    def sidecar(self, index: int, steps: Sequence[_Step], evidence: EpisodeEvidence) -> dict:
        origin_ns = _ns(steps[0].time_s)
        times = [_ns(s.time_s) - origin_ns for s in steps]
        vector = {"dtype": "float32", "shape": [len(C9_JOINTS)], "profile": FEATURE_PROFILE}
        features = {key: {"dtype": "video", "shape": list(_camera(self.cameras, gym).shape), "fps": self.fps, "encoding": ENCODING}
                    for key, gym in c9_image_keys(self.cameras).items()}
        features.update({key: dict(vector, dimensions=dims) for key, dims in feature_dimensions().items()})
        return {
            "contract_version": CONTRACT_VERSION,
            "native_lerobot": {
                "format_version": FORMAT_VERSION, "dataset_id": self.dataset_id, "dataset_revision": self.dataset_revision,
                "episode_id": evidence.episode_id, "episode_index": index, "length": len(steps), "fps": self.fps,
                "task": {"task_index": TASK_INDEX, "instruction": self.instruction},
                "features": features,
            },
            "openamrobot": {
                "timebase": {"clock_domain": CLOCK_DOMAIN, "unit": "ns", "origin": "recording_start", "ordering_rule": "monotonic"},
                "synchronization": {"status": "declared", "tolerance_ns": 0,
                                    "basis": "one simulated clock: every stream of a frame is produced at the same simulated time"},
                "action_semantics": {
                    "values": "sent_post_clip", "timestamp": "command_issued",
                    "observation_relationship": "action[t] is chosen from observation[t] and sent before the next frame",
                    "capture_provenance": "the Gym episode loop (rollout.run_episode) clips the policy's action to the joint limits and sends it",
                },
                "streams": self._streams(origin_ns, steps),
                "samples": [self._sample(index, i, t, steps[i]) for i, t in enumerate(times)],
                "outcome": {"status": evidence.status, "reason": evidence.reason},
                "events": [],
                "provenance": {
                    "data_origin": "synthetic", "source_profile": SOURCE_PROFILE,
                    "robot_configuration_hash": self.robot_configuration_hash,
                    "software": self.software,
                    "lerobot_compatibility": {"inspected_baseline": dict(LEROBOT_BASELINE), "validated_release_pin": self.release_pin},
                },
                "recording": {"start_timestamp_ns": 0, "end_timestamp_ns": times[-1], "status": "complete"},
            },
        }

    def _configurations(self) -> Dict[str, Any]:
        """The configuration each stream declares by hash, by C9 stream name."""
        configs: Dict[str, Any] = {}
        extrinsics = self.backend.get("camera_extrinsics") or {}
        for c9, robot, _ in C9_CAMERAS:
            camera = self.cameras.by_key(robot)
            # The camera's mounting is part of its calibration, so it is in the bytes the calibration version hashes: the pose
            # in the robot's root body at the state the backend was described in (the recorder describes it after reset, at the
            # task's start keyframe). The head and wrist cameras move from there; POSES_FORMAT has them per frame.
            mounting = extrinsics.get(robot)
            configs[c9] = {"sim_name": camera.sim_name, "shape": camera.shape, "fovy_deg": camera.fovy_deg,
                           "intrinsics": camera.intrinsics,
                           "distortion": "none: the simulator renders an ideal pinhole camera (spec.Camera.intrinsics)",
                           "mounting": dict(mounting, state=self.backend.get("keyframe")) if mounting else
                                       {"status": "not_reported", "reason": "the backend's describe() gives no camera_extrinsics"},
                           "model_sha256": self.backend.get("model_sha256")}
        joints = {"profile": self.layout.profile, "joints": [c9 for _, c9 in C9_JOINTS], "unit": "degree", "conversion": UNIT_STAND_IN}
        configs["robot_state"] = joints
        configs["action"] = dict(joints, rate_hz=self.fps)
        return configs

    def _calibration_id(self, c9: str) -> str:
        camera = self.cameras.by_key(dict((c, r) for c, r, _ in C9_CAMERAS)[c9])
        return f"{camera.calibration_source}:{camera.sim_name}:{camera.width}x{camera.height}:fovy{camera.fovy_deg:g}"

    def source_profile(self) -> dict:
        """What `SOURCE_PROFILE` names: the state and action dimensions, the cameras and the rate."""
        return {"id": SOURCE_PROFILE, "fps": self.fps, "dimensions": feature_dimensions(),
                "cameras": {c9: self.configurations[c9] for c9, _, _ in C9_CAMERAS}}

    def _write_artifacts(self, robot_configuration: Optional[bytes]) -> List[dict]:
        """Write the bytes behind each declared hash under ARTIFACT_DIR and list them in ARTIFACTS_FILE, in the form C10's policy
        takes (`artifacts` entries; the source profile under `source_profile`)."""
        folder = self.root / ARTIFACT_DIR
        folder.mkdir(parents=True, exist_ok=True)
        records: List[dict] = []

        def put(name: str, data: bytes, **record: Any) -> dict:
            (folder / name).write_bytes(data)
            entry = dict(record, path=f"{ARTIFACT_DIR}/{name}", sha256=sha256_bytes(data))
            records.append(entry)
            return entry

        if robot_configuration is not None:
            put("robot-configuration.xml", robot_configuration, kind="robot_configuration",
                what="the scene and robot model files the backend loaded, XML comments removed, as hashed for model_sha256")
        cameras = [c9 for c9, _, _ in C9_CAMERAS]
        for name, config in self.configurations.items():
            entry = put(f"stream-{name}.json", canonical_bytes(config), kind="stream_configuration", stream=name,
                        what="the stream's configuration as hashed for its configuration_hash")
            if name in cameras:   # the calibration is the simulation model's camera, the same bytes (calibration.version)
                records.append({"kind": "calibration", "stream": name, "path": entry["path"], "sha256": entry["sha256"],
                                "id": self._calibration_id(name), "version": entry["sha256"],
                                "what": "the simulated camera's values from the model; no measured residual"})
        put("source-profile.json", canonical_bytes(self.source_profile()), kind="source_profile", id=SOURCE_PROFILE,
            what="the source profile the sidecars name")
        (self.root / ARTIFACTS_FILE).write_text(json.dumps(records, indent=1), encoding="utf-8")
        return records

    def _clock(self, origin_ns: int, steps: Sequence[_Step]) -> dict:
        return {"clock_domain": CLOCK_DOMAIN, "raw_unit": "ns", "mapping_to_authoritative": {
            "status": "valid", "method": "simulated nanoseconds minus the first frame's", "source_origin": origin_ns,
            "authoritative_origin_ns": 0, "scale_ns_per_source_unit": 1,
            "validity": {"source_start": _ns(steps[0].time_s), "source_end": _ns(steps[-1].time_s)}}}

    def _streams(self, origin_ns: int, steps: Sequence[_Step]) -> dict:
        clock = self._clock(origin_ns, steps)
        device = dict(clock, availability="available")
        streams = {}
        for c9, robot, role in C9_CAMERAS:
            camera = self.cameras.by_key(robot)
            config_hash = sha256_of(self.configurations[c9])
            streams[c9] = {
                "native_feature_key": f"observation.images.{c9}", "role": role, "physical_id": camera.sim_name,
                "configuration_hash": config_hash,
                "frame": {"width": camera.width, "height": camera.height, "fps": self.fps, "encoding": ENCODING, "stereo_view": "mono"},
                "calibration": {"id": self._calibration_id(c9), "version": config_hash,
                                "residual": dict(self.residual)},
                "timestamps": {"capture_source": "device", "host_receipt": clock, "device": device},
            }
        streams["robot_state"] = {"native_feature_key": "observation.state", "configuration_hash": sha256_of(self.configurations["robot_state"]),
                                  "value_semantics": "measured", "reference_frame": None,
                                  "reference_frame_reason": "Joint-space positions do not use a Cartesian reference frame.",
                                  "timestamps": {"capture_source": "device", "host_receipt": clock, "device": device}}
        streams["action"] = {"native_feature_key": "action", "configuration_hash": sha256_of(self.configurations["action"]),
                             "reference_frame": None,
                             "reference_frame_reason": "Joint-space position commands do not use a Cartesian reference frame.",
                             "timestamps": {"capture_source": "host_receipt", "host_receipt": clock,
                                            "device": {"availability": "unavailable",
                                                       "reason": "a command from the episode loop; no device acquires it"}}}
        return streams

    def _sample(self, episode: int, frame: int, time_ns: int, step: _Step) -> dict:
        raw = _ns(step.time_s)
        stamp = {"status": "valid", "raw": raw, "mapped_authoritative_ns": time_ns}
        streams = {}
        for name in [c9 for c9, _, _ in C9_CAMERAS] + ["robot_state", "action"]:
            device = name != "action"
            streams[name] = {"sequence_id": frame, "source_frame_id": f"{name}:{raw}", "health": "fresh",
                             "selection_timestamp_source": "device" if device else "host_receipt", "selected_timestamp_ns": time_ns,
                             "host_receipt": stamp,
                             "device_timestamp": stamp if device else {"status": "unavailable", "reason": "no device time for a command"},
                             "measured_skew_ns": 0}
        return {"episode_index": episode, "frame_index": frame, "task_index": TASK_INDEX, "authoritative_timestamp_ns": time_ns, "streams": streams}


def _camera(cameras: CameraMap, observation_key: str):
    for camera in cameras.cameras:
        if camera.observation_key == observation_key:
            return camera
    raise KeyError(observation_key)


def _ns(seconds: float) -> int:
    return int(round(seconds * 1e9))
