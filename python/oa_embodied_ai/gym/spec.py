"""Observation and action specs: joint layout and cameras, read from the pinned robot.

Joint names, limits and order, and camera names and fields of view, come from the generated robot model (`robot_file` in the robot pin);
which joints the policy drives comes from the robot's controller file (`controllers_file`), read at the pinned commit. The robot pin (`config/robots/<robot>/robot.yaml`) adds only what is our choice: the controllers the policy drives, the
action rate and the image size.
"""

from __future__ import annotations

import functools
import math
import os
import pathlib
import subprocess
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml

CONFIG_DIR = pathlib.Path(__file__).resolve().parent / "config"
TASKS_DIR = CONFIG_DIR / "tasks"     # one folder per task, named after it: task.yaml, gate.yaml, scenarios/
SCENES_DIR = CONFIG_DIR / "scenes"   # one file per scene: <name>.yaml, the composed model a backend loads
ROBOTS_DIR = CONFIG_DIR / "robots"   # one folder per robot: robot.yaml, the robot pin
PICK_LIFT = "grocery-pick-lift"      # the rc.2 task (use case 1)
DEFAULT_SCENE = "grocery"            # the scene a backend loads unless told otherwise
DEFAULT_ROBOT = "bp000"              # the robot of the default scene
CHECKOUT_ENV = "OA_UPPERBODY_SW"     # the upperbody-sw checkout holding the pinned robot; default: next to the embodied-ai checkout
DEFAULT_CHECKOUT = pathlib.Path(__file__).resolve().parents[4] / "openamr-upperbody-sw"


class RobotModelMissing(RuntimeError):
    """The pinned robot model or controller file is not in the checkout, or MuJoCo is not installed to read the model."""


def upperbody_checkout() -> pathlib.Path:
    return pathlib.Path(os.environ.get(CHECKOUT_ENV) or DEFAULT_CHECKOUT)


def task_dir(name: str, directory: pathlib.Path = TASKS_DIR) -> pathlib.Path:
    """The folder of the task called `name`."""
    return pathlib.Path(directory) / name


def task_config_path(name: str, directory: pathlib.Path = TASKS_DIR) -> pathlib.Path:
    """The config file of the task called `name`."""
    return task_dir(name, directory) / "task.yaml"


def scene_path(scene: str, base: pathlib.Path = SCENES_DIR) -> pathlib.Path:
    """A scene by name (`config/scenes/<name>.yaml`), or a path to a scene file of one's own, relative to `base`."""
    if str(scene).endswith(".yaml"):
        return pathlib.Path(base) / scene
    return SCENES_DIR / f"{scene}.yaml"


def robot_dir(robot: str = DEFAULT_ROBOT, directory: pathlib.Path = ROBOTS_DIR) -> pathlib.Path:
    """The folder of the robot called `robot`."""
    return pathlib.Path(directory) / robot

# C9's camera keys in the C11 trainer's order (embodied-ai PR #5). The Gym uses the robot's camera names; these are for mapping to C9.
C9_CAMERA_KEYS: Tuple[str, ...] = ("head", "base", "camera_wrist_left", "camera_wrist_right")
IMAGE_KEY_PREFIX = "observation.images."


def load_yaml(path: pathlib.Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return data


@dataclass(frozen=True)
class Conventions:
    units: Mapping[str, str]
    quaternion_order: str
    camera_frame: str
    world_up: str
    gripper: str

    def __post_init__(self) -> None:
        # Poses are stored as wxyz throughout the Gym; the config declares that, it can't switch it.
        if self.quaternion_order != "wxyz":
            raise ValueError("quaternion_order must be wxyz inside the Gym; convert in the backend")


def load_conventions(path: pathlib.Path = CONFIG_DIR / "conventions.yaml") -> Conventions:
    data = load_yaml(path)
    return Conventions(**{k: data[k] for k in ("units", "quaternion_order", "camera_frame", "world_up", "gripper")})


@dataclass(frozen=True)
class Joint:
    """One controlled joint. Canonical value = sign * simulator value, in radians."""

    name: str
    sim_joint: str
    sim_actuator: str
    sign: int
    lower: float
    upper: float

    @property
    def dimension(self) -> str:
        """The dimension name in a state or action, e.g. `openarm_left_joint1.pos`."""
        return f"{self.name}.pos"


@dataclass(frozen=True)
class JointLayout:
    profile: str
    rate_hz: float
    joints: Tuple[Joint, ...]
    source: str = ""
    stand_in: str = ""

    def __post_init__(self) -> None:
        names = [j.name for j in self.joints]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate joint names in layout {self.profile}")
        for joint in self.joints:
            if joint.sign not in (1, -1):
                raise ValueError(f"{joint.name}: sign must be 1 or -1")
            if not joint.lower < joint.upper:
                raise ValueError(f"{joint.name}: lower limit must be below upper limit")
        if self.rate_hz <= 0:
            raise ValueError("rate_hz must be positive")

    @property
    def dim(self) -> int:
        return len(self.joints)

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(j.name for j in self.joints)

    @property
    def dimensions(self) -> Tuple[str, ...]:
        return tuple(j.dimension for j in self.joints)

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.lower for j in self.joints], dtype=np.float64)

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.upper for j in self.joints], dtype=np.float64)

    @property
    def signs(self) -> np.ndarray:
        return np.array([j.sign for j in self.joints], dtype=np.float64)

    def to_canonical(self, sim_values: Sequence[float]) -> np.ndarray:
        """Simulator joint values, in layout order, to canonical radians."""
        return self.signs * self._vector(sim_values)

    def to_sim(self, canonical: Sequence[float]) -> np.ndarray:
        """Canonical radians to simulator joint values, in layout order."""
        return self.signs * self._vector(canonical)

    def clip(self, canonical: Sequence[float]) -> np.ndarray:
        return np.clip(self._vector(canonical), self.lower, self.upper)

    def _vector(self, values: Sequence[float]) -> np.ndarray:
        vector = np.asarray(values, dtype=np.float64)
        if vector.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {vector.shape}")
        return vector


@dataclass(frozen=True)
class Camera:
    key: str
    sim_name: str
    width: int
    height: int
    fovy_deg: float
    calibration_source: str

    @property
    def observation_key(self) -> str:
        return IMAGE_KEY_PREFIX + self.key

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.height, self.width, 3)

    @property
    def intrinsics(self) -> Dict[str, float]:
        """Pinhole intrinsics in pixels: square pixels, principal point in the image centre, no distortion."""
        focal = self.height / 2 / math.tan(math.radians(self.fovy_deg) / 2)
        return {"fx": focal, "fy": focal, "cx": self.width / 2, "cy": self.height / 2}


@dataclass(frozen=True)
class CameraMap:
    cameras: Tuple[Camera, ...]
    source: str = ""
    stand_in: str = ""

    def __post_init__(self) -> None:
        problems = camera_map_problems(self.cameras)
        if problems:
            raise ValueError("invalid camera map: " + "; ".join(problems))

    @property
    def keys(self) -> Tuple[str, ...]:
        return tuple(c.key for c in self.cameras)

    def by_key(self, key: str) -> Camera:
        for camera in self.cameras:
            if camera.key == key:
                return camera
        raise KeyError(key)

    @property
    def calibrated(self) -> bool:
        return all(c.calibration_source == "calibration" for c in self.cameras)


def camera_map_problems(cameras: Sequence[Camera]) -> list:
    """Everything wrong with a camera map: no cameras, duplicated or side-swapped cameras, bad resolution."""
    problems = [] if cameras else ["no cameras"]
    keys = [c.key for c in cameras]
    sims = [c.sim_name for c in cameras]
    if len(set(keys)) != len(keys):
        problems.append(f"keys are not unique: {keys}")
    if len(set(sims)) != len(sims):
        problems.append(f"simulator names are not unique: {sims}")
    for camera in cameras:
        for side, other in (("left", "right"), ("right", "left")):
            if side in camera.key and (other in camera.sim_name or side not in camera.sim_name):
                problems.append(f"{camera.key} maps to {camera.sim_name}: left/right swapped or unclear")
        if camera.width <= 0 or camera.height <= 0:
            problems.append(f"{camera.key}: resolution must be positive")
    return problems


# The facts read from the robot and from the scene: must match `reads` in robot.yaml and scene.yaml (tests check).
ROBOT_READS = ("joints", "cameras", "fingers", "root")
SCENE_READS = ("product", "environment", "world", "product_start")


def choice(pin: dict, key: str):
    """One of our choices in a robot, scene or task file (`choices.<key>.value`); each states its owner and its basis."""
    entry = pin["choices"][key]
    for field_name in ("owner", "basis"):
        if not str(entry.get(field_name, "")).strip():
            raise ValueError(f"choice {key} states no {field_name}")
    return entry["value"]


def _chosen(pin: dict, key: str, passed):
    """A choice passed by the caller (a backend), else the file's default; and a note of which, for the run manifest."""
    if passed is None:
        return choice(pin, key), f"{key} {choice(pin, key)} (default, robot.yaml; owner {pin['choices'][key]['owner']})"
    return passed, f"{key} {passed} (passed by the caller)"


def hand_side(name: str) -> Optional[str]:
    """`left` or `right` from a robot name (`openarm_left_joint1`, `left_wrist_camera`), None if it names neither or both."""
    sides = [side for side in ("left", "right") if side in name.split("_")]
    return sides[0] if len(sides) == 1 else None


def robot_pin(robot: str = DEFAULT_ROBOT, robots: pathlib.Path = ROBOTS_DIR) -> dict:
    return load_yaml(robot_dir(robot, robots) / "robot.yaml")


@functools.lru_cache(maxsize=None)
def _model(path: str):
    try:
        import mujoco
    except ImportError as error:
        raise RobotModelMissing("reading the robot model needs the mujoco package") from error
    return mujoco.MjModel.from_xml_path(path)


@functools.lru_cache(maxsize=None)
def _git_show(checkout: str, commit: str, relative: str, patches: Tuple[str, ...]) -> str:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", checkout, *args], capture_output=True, text=True, check=True).stdout

    def show(revision: str) -> Optional[str]:   # None: the file is not in that revision
        run = subprocess.run(["git", "-C", checkout, "show", f"{revision}:{relative}"], capture_output=True, text=True)
        return run.stdout if run.returncode == 0 else None

    try:
        git("rev-parse", "--verify", f"{commit}^{{commit}}")
        text = show(commit)
        for patch in patches:
            if relative not in git("show", "--name-only", "--format=", patch).split():
                continue
            # A cherry-pick gives the patch's version of the file exactly when the patch was made on the version the tree has.
            if show(f"{patch}^") != text:
                raise ValueError(f"{relative}: patch {patch} was made on another version of it than {commit} with the earlier "
                                 "patches has; read it from the patched tree")
            text = show(patch)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RobotModelMissing(f"{relative} at {commit} or a patch is not readable in {checkout} (set {CHECKOUT_ENV})") from error
    if text is None:
        raise RobotModelMissing(f"{relative} is not in {commit} with its patches ({checkout})")
    return text


def pinned_text(relative: str, pin: dict, checkout: Optional[pathlib.Path] = None) -> str:
    """A source file of the pinned repository as it is at the pinned commit with the pin's patches applied in order (`git show`),
    whatever the checkout has checked out. A file a patch changes is read from that patch's commit, and refused if the patch was
    made on another version of the file."""
    patches = tuple(patch["commit"] for patch in pin.get("patches") or ())
    return _git_show(str(checkout or upperbody_checkout()), pin["commit"], relative, patches)


def pinned_yaml(relative: str, pin: dict, checkout: Optional[pathlib.Path] = None) -> dict:
    data = yaml.safe_load(pinned_text(relative, pin, checkout))
    if not isinstance(data, dict):
        raise ValueError(f"{relative}: expected a mapping")
    return data


def model_body_position(model_file: pathlib.Path, body: str) -> Tuple[float, float, float]:
    """Where a body is in a built model at its initial state (world frame, metres)."""
    if not pathlib.Path(model_file).is_file():
        raise RobotModelMissing(f"{model_file} not found: build it or set {CHECKOUT_ENV}")
    import mujoco

    model = _model(str(model_file))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return tuple(float(v) for v in data.body(body).xpos)


def _robot_files(pin: dict, checkout: pathlib.Path):
    """The pinned robot model (a build output; the backend checks it against `model_sha256`) and the controller file at the pin."""
    model = checkout / pin["robot_file"]
    if not model.is_file():
        raise RobotModelMissing(f"{model} not found: build the robot ({robot_dir(pin['name']) / 'robot.yaml'}) or set {CHECKOUT_ENV}")
    return _model(str(model)), pinned_yaml(pin["controllers_file"], pin, checkout)


def _controlled_joints(controllers: dict, chosen: Sequence[str]) -> set:
    joints = set()
    for name in chosen:
        params = controllers.get(name, {}).get("ros__parameters")
        if params is None:
            raise ValueError(f"controller {name} is not in the controller file")
        joints.update(params.get("joints") or [params["joint"]])
    return joints


def load_joint_layout(robot: str = DEFAULT_ROBOT, checkout: Optional[pathlib.Path] = None, *, rate_hz: Optional[float] = None,
                      policy_controllers: Optional[Sequence[str]] = None) -> JointLayout:
    """The joints driven by the policy's controllers, in the model's actuator order, with the model's names and limits.

    The rate and the controllers are choices: a backend may pass its own, otherwise robot.yaml's defaults apply. Names, limits and
    order are robot facts and cannot be passed. `source` says which choices were passed and which are defaults."""
    pin = robot_pin(robot)
    model, controllers = _robot_files(pin, pathlib.Path(checkout or upperbody_checkout()))
    chosen, controllers_note = _chosen(pin, "policy_controllers", None if policy_controllers is None else list(policy_controllers))
    rate, rate_note = _chosen(pin, "action_rate_hz", rate_hz)
    driven = _controlled_joints(controllers, chosen)
    joints = []
    for index in range(model.nu):
        joint = model.joint(int(model.actuator_trnid[index, 0]))
        if joint.name in driven:
            lower, upper = (float(v) for v in joint.range)
            joints.append(Joint(name=joint.name, sim_joint=joint.name, sim_actuator=model.actuator(index).name, sign=1,
                                lower=lower, upper=upper))
    missing = driven - {j.name for j in joints}
    if missing:
        raise ValueError(f"no actuator in the model for {sorted(missing)}")
    return JointLayout(profile=f"{pin['name']}: " + ", ".join(chosen), rate_hz=float(rate), joints=tuple(joints),
                       source=f"{pin['robot_file']} and {pin['controllers_file']} at {pin['commit']}; {controllers_note}; {rate_note}",
                       stand_in=pin.get("layout_stand_in", ""))


def load_camera_map(robot: str = DEFAULT_ROBOT, checkout: Optional[pathlib.Path] = None, *, width: Optional[int] = None,
                    height: Optional[int] = None) -> CameraMap:
    """Every camera of the model, in model order, with the model's name and field of view.

    The image size is a choice: a backend may pass its own, otherwise robot.yaml's default applies."""
    pin = robot_pin(robot)
    model, _ = _robot_files(pin, pathlib.Path(checkout or upperbody_checkout()))
    if (width is None) != (height is None):
        raise ValueError("pass both width and height, or neither")
    image, image_note = _chosen(pin, "image", None if width is None else {"width": width, "height": height})
    width, height = int(image["width"]), int(image["height"])
    cameras = tuple(Camera(key=model.camera(i).name, sim_name=model.camera(i).name, width=width, height=height,
                           fovy_deg=float(model.cam_fovy[i]), calibration_source="sim-model") for i in range(model.ncam))
    return CameraMap(cameras=cameras, source=f"{pin['robot_file']} at {pin['commit']}; {image_note}",
                     stand_in=pin.get("cameras_stand_in", ""))


@dataclass(frozen=True)
class RobotBodies:
    """The robot's bodies the task's roles bind to (robot.yaml `reads`: fingers, root)."""

    root: str
    fingers: Mapping[str, Tuple[str, ...]]   # hand side -> finger bodies


def gripper_joints(robot: str = DEFAULT_ROBOT, checkout: Optional[pathlib.Path] = None) -> Dict[str, str]:
    """Each hand's gripper joint (`left`/`right` -> joint name): the joint of each gripper controller in the robot's controller file,
    read at the pin. Reads no model, so it needs no MuJoCo."""
    pin = robot_pin(robot)
    controllers = pinned_yaml(pin["controllers_file"], pin, checkout)
    found: Dict[str, str] = {}
    for name, entry in controllers["controller_manager"]["ros__parameters"].items():
        if not isinstance(entry, dict) or not str(entry.get("type", "")).endswith("GripperActionController"):
            continue
        side = hand_side(name)
        if side is None or side in found:
            raise ValueError(f"gripper controller {name}: cannot tell its hand")
        found[side] = controllers[name]["ros__parameters"]["joint"]
    return found


def load_robot_bodies(robot: str = DEFAULT_ROBOT, checkout: Optional[pathlib.Path] = None) -> RobotBodies:
    pin = robot_pin(robot)
    model, controllers = _robot_files(pin, pathlib.Path(checkout or upperbody_checkout()))
    import mujoco
    roots = [model.body(i).name for i in range(1, model.nbody) if model.body_parentid[i] == 0]
    if len(roots) != 1:
        raise ValueError(f"the robot model has {len(roots)} top-level bodies {roots}, expected one")
    types = controllers["controller_manager"]["ros__parameters"]
    fingers: Dict[str, Tuple[str, ...]] = {}
    for name, entry in types.items():
        if not isinstance(entry, dict) or not str(entry.get("type", "")).endswith("GripperActionController"):
            continue
        joint = model.joint(controllers[name]["ros__parameters"]["joint"]).id
        mimics = [int(model.eq_obj1id[i]) for i in range(model.neq)
                  if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and int(model.eq_obj2id[i]) == joint]
        side = hand_side(name)
        if side is None or side in fingers:
            raise ValueError(f"gripper controller {name}: cannot tell its hand")
        fingers[side] = tuple(model.body(int(model.jnt_bodyid[j])).name for j in [joint] + mimics)
    return RobotBodies(root=roots[0], fingers=fingers)


@dataclass(frozen=True)
class SceneBodies:
    """The scene's bodies and facts the task's roles bind to (scene.yaml `reads`)."""

    product: str
    environment: Tuple[str, ...]
    world: str
    product_start: Tuple[float, float, float]


def load_scene_bodies(scene: dict, checkout: Optional[pathlib.Path] = None) -> SceneBodies:
    """`scene` is load_scene()'s dict (the scene file merged with its robot pin)."""
    checkout = pathlib.Path(checkout or upperbody_checkout())
    product = pinned_yaml(scene["scene_source"], scene, checkout)["product"]["name"]
    root = load_robot_bodies(scene["robot"], checkout).root
    path = checkout / scene["scene_file"]
    if not path.is_file():
        raise RobotModelMissing(f"{path} not found: build the scene or set {CHECKOUT_ENV}")
    model = _model(str(path))

    def top(body: int) -> str:
        while model.body_parentid[body] != 0:
            body = int(model.body_parentid[body])
        return model.body(body).name

    environment = tuple(model.body(i).name for i in range(model.nbody) if i == 0 or top(i) not in (root, product))
    return SceneBodies(product=product, environment=environment, world=model.body(0).name,
                       product_start=model_body_position(path, product))


@dataclass(frozen=True)
class ObservationSpec:
    """What every observation must look like: one uint8 image per C9 camera, in order, plus the canonical joint state."""

    layout: JointLayout
    cameras: CameraMap

    @property
    def image_keys(self) -> Tuple[str, ...]:
        return tuple(c.observation_key for c in self.cameras.cameras)

    def problems(self, images: Mapping[str, np.ndarray], state: np.ndarray) -> list:
        found = []
        if tuple(images.keys()) != self.image_keys:
            found.append(f"image keys {list(images.keys())} != {list(self.image_keys)}")
        for camera in self.cameras.cameras:
            image = images.get(camera.observation_key)
            if image is None:
                continue
            if image.shape != camera.shape:
                found.append(f"{camera.observation_key}: shape {image.shape} != {camera.shape}")
            if image.dtype != np.uint8:
                found.append(f"{camera.observation_key}: dtype {image.dtype} != uint8")
        state = np.asarray(state)
        if state.shape != (self.layout.dim,):
            found.append(f"state shape {state.shape} != ({self.layout.dim},)")
        elif not np.all(np.isfinite(state)):
            found.append("state has non-finite values")
        return found
