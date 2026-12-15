"""RC2-AG02: the MuJoCo backend on the OpenAMRobot 2.0 model, in the grocery scene. Replaces backends/mujoco_temp.py.

The robot is the MJCF that upperbody-sw's generator (simulation/tools/generate.py, upperbody-sw #69) makes for bp000 at the robot pin
(config/robots/bp000/robot.yaml: repository, commit, patches). The scene is composed around it the way config/scenes/grocery.yaml
says (simulation/scenes/grocery/compose_mujoco.py at the same pin, from draft upperbody-sw #87). Both are read from an upperbody-sw
checkout ($OA_UPPERBODY_SW) and never copied or edited here.

Before anything is loaded the backend refuses to run:
- when the pin's expansion hash is not an entry of simulation/expansion_lock.yaml at the pinned commit (the digital-twin lock mirror),
  unless the caller passes allow_unlocked=True; that is then recorded in describe() as `lock: "NOT IN LOCK (allowed by the caller)"`;
- when the robot file in the scene directory was not generated from that expansion;
- when the scene and robot files differ from the pinned model_sha256, unless the caller passes the hash it expects (recorded in
  describe() next to the pinned one);
- when the installed MuJoCo is not the version the pinned repository installs.

Control: one joint position target per policy joint (by default both arms and both grippers, 16 values, each hand its own gripper
value) for 1 / rate seconds (default 30 Hz). The lift is held at its keyframe; the wheels are not commanded. Gravity feed-forward on
the 14 arm joints, controller side, as in mujoco_temp.py, and declared in describe(). Simulation only.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from oa_embodied_ai.gym.interfaces import BodyState, Contact, Observation, SimulationError, TaskState
from oa_embodied_ai.gym.manifest import load_scene
from oa_embodied_ai.gym.scenarios import Scenario
from oa_embodied_ai.gym.spec import (CHECKOUT_ENV, CameraMap, JointLayout, load_camera_map, load_joint_layout, load_robot_bodies,
                                     pinned_yaml, upperbody_checkout)

KEYFRAME = "L1000_home"   # the start state, as mujoco_temp.py; proposed on #15 to move into task.yaml
SETTLE_S = 0.4            # as mujoco_temp.py: the base settles on its wheels and the product on the tote
LOCK_FILE = "simulation/expansion_lock.yaml"   # read at the robot pin's commit (with its patches)


class ModelNotLocked(RuntimeError):
    """The pinned robot's expansion hash is not in the digital-twin lock: the model is not one the robot team has locked."""


def locked_hashes(scene: Mapping[str, Any], checkout: Optional[pathlib.Path] = None) -> set:
    """Every combined-model expansion hash of the lock mirror at the robot pin."""
    lock = pinned_yaml(LOCK_FILE, dict(scene), checkout)
    return {str(entry["sha256"]) for entry in lock.get("entries", [])}


def model_hash(scene_file: pathlib.Path, robot_file_name: str) -> str:
    """SHA-256 of the scene and the robot file it includes, without XML comments (as mujoco_temp.py). Mesh files are not hashed."""
    robot = (scene_file.parent / robot_file_name).read_bytes()
    return hashlib.sha256(re.sub(rb"<!--.*?-->", b"", scene_file.read_bytes() + robot, flags=re.DOTALL)).hexdigest()


class MujocoOpenAMRobotBackend:
    def __init__(self, layout: Optional[JointLayout] = None, cameras: Optional[CameraMap] = None, *,
                 scene: Optional[Mapping[str, Any]] = None, checkout: Optional[pathlib.Path] = None,
                 allow_unlocked: bool = False, expected_model_sha256: Optional[str] = None) -> None:
        import mujoco

        self._mj = mujoco
        self.scene = dict(scene or load_scene())
        self.checkout = pathlib.Path(checkout or upperbody_checkout())
        self.layout = layout or load_joint_layout(checkout=self.checkout)
        self.cameras = cameras or load_camera_map(checkout=self.checkout)
        if mujoco.__version__ != self.scene["mujoco_version"]:
            raise RuntimeError(f"MuJoCo {mujoco.__version__} is installed, the robot pin's repository installs {self.scene['mujoco_version']}")
        expansion = str(self.scene["expansion_sha256"])
        in_lock = expansion in locked_hashes(self.scene, self.checkout)
        if not in_lock and not allow_unlocked:
            raise ModelNotLocked(f"expansion {expansion} (robot pin {self.scene['commit'][:7]} with {len(self.scene.get('patches') or [])} "
                                 f"patches) is not in {LOCK_FILE} at that pin: refusing to run")
        self._lock = "in lock" if in_lock else "NOT IN LOCK (allowed by the caller)"
        path = self.checkout / self.scene["scene_file"]
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: build the scene (config/scenes/grocery.yaml) or set {CHECKOUT_ENV}")
        robot_name = pathlib.Path(self.scene["robot_file"]).name
        if expansion.encode() not in (path.parent / robot_name).read_bytes():
            raise ValueError(f"{path.parent}: the robot was not generated from expansion {expansion}")
        self._model_sha256 = model_hash(path, robot_name)
        wanted = expected_model_sha256 or self.scene["model_sha256"]
        if self._model_sha256 != wanted:
            raise ValueError(f"{path.parent}: the scene or robot file has model_sha256 {self._model_sha256}, expected {wanted}")
        self._model_override = expected_model_sha256 is not None and expected_model_sha256 != self.scene["model_sha256"]
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self._root = self.model.body(load_robot_bodies(checkout=self.checkout).root).id
        self._look_up_names()
        self._check_config_matches_model()
        self._renderers: Dict[tuple, Any] = {}
        self._objects: Dict[str, Dict[str, Any]] = {}
        self._at_reset: Optional[Mapping[str, BodyState]] = None
        self._touched: set = set()   # body pairs in contact during any physics step since the last step() or reset()

    # Backend interface
    def reset(self, scenario: Scenario) -> Observation:
        model, data = self.model, self.data
        self._mj.mj_resetDataKeyframe(model, data, model.key(KEYFRAME).id)
        self._objects = {name: self._object(name) for name in scenario.objects}
        for name, pose in scenario.objects.items():
            address = self._objects[name]["qpos"]
            data.qpos[address:address + 7] = pose   # both xyz + wxyz
        data.ctrl[:] = 0
        data.ctrl[self._actuators] = data.qpos[self._qpos]
        data.ctrl[self._lift_actuator] = data.qpos[self._lift_qpos]
        self._mj.mj_forward(model, data)
        self._advance(int(round(SETTLE_S / model.opt.timestep)))
        data.time = 0.0
        self._touched = set()
        self._at_reset = self._measure()
        return self._observe()

    def step(self, action: np.ndarray) -> Observation:
        if self._at_reset is None:
            raise RuntimeError("step() before reset()")
        action = np.asarray(action, dtype=float)
        if action.shape != (self.layout.dim,) or not np.all(np.isfinite(action)):
            raise ValueError(f"an action is {self.layout.dim} finite values, got shape {action.shape}")
        self.data.ctrl[self._actuators] = self.layout.to_sim(action)
        self._touched = set()
        self._advance(self._substeps, collect=True)
        return self._observe()

    def contacts(self) -> List[Contact]:
        """Body pairs in contact at the end of the control step (the interface's meaning, as mujoco_temp.py)."""
        return [Contact(self.model.body(a).name, self.model.body(b).name) for a, b in sorted(self._pairs_now())]

    def contacts_since_last_step(self) -> List[Contact]:
        """Every body pair in contact in any physics step of the last control step, so a touch shorter than one step is not missed.
        Not part of `Backend` yet (open on #15)."""
        return [Contact(self.model.body(a).name, self.model.body(b).name) for a, b in sorted(self._touched | self._pairs_now())]

    def task_state(self) -> TaskState:
        return TaskState(bodies=self._measure(), at_reset=self._at_reset)

    def describe(self) -> Dict[str, Any]:
        return {"simulator": "mujoco", "version": self._mj.__version__, "backend": "RC2-AG02 mujoco_openamrobot",
                "stand_in": False,
                "upperbody_sw": {"repository": self.scene["repository"], "commit": self.scene["commit"],
                                 "patches": [p.get("commit") for p in self.scene.get("patches") or []]},
                "expansion_sha256": self.scene["expansion_sha256"], "lock": self._lock,
                "model_sha256": self._model_sha256, "model_sha256_pinned": self.scene["model_sha256"],
                "model_sha256_override": self._model_override,
                "nq": int(self.model.nq), "nv": int(self.model.nv), "timestep_s": float(self.model.opt.timestep),
                "substeps": self._substeps, "rate_hz": float(self.layout.rate_hz), "keyframe": KEYFRAME, "settle_s": SETTLE_S,
                "gravity_feed_forward": "14 arm joints, controller side",
                "camera_extrinsics": {c.key: self._extrinsics(c.sim_name) for c in self.cameras.cameras},
                "root_pose": [float(v) for v in self._pose(self._root)]}

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}

    # helpers
    def _look_up_names(self) -> None:
        model = self.model
        joints = [model.joint(j.sim_joint) for j in self.layout.joints]
        self._qpos = np.array([j.qposadr[0] for j in joints])
        self._arm_dofs = np.array([j.dofadr[0] for j in joints if "finger" not in j.name])
        self._actuators = np.array([model.actuator(j.sim_actuator).id for j in self.layout.joints])
        self._lift_actuator = model.actuator("lift_joint_position").id
        self._lift_qpos = model.joint("lift_joint").qposadr[0]
        self._hands = {side: model.body(f"openarm_{side}_grasp_frame").id for side in ("left", "right")}
        self._substeps = int(round(1.0 / (self.layout.rate_hz * model.opt.timestep)))

    def _check_config_matches_model(self) -> None:
        problems = []
        for joint in self.layout.joints:
            limits = sorted(joint.sign * self.model.joint(joint.sim_joint).range)
            if not np.allclose(limits, (joint.lower, joint.upper), rtol=0, atol=1e-4):
                problems.append(f"{joint.name}: limits {limits} in the model, {[joint.lower, joint.upper]} in the layout")
        for camera in self.cameras.cameras:
            fovy = float(self.model.camera(camera.sim_name).fovy[0])
            if abs(fovy - camera.fovy_deg) > 0.01:
                problems.append(f"{camera.key}: fovy {fovy} in the model, {camera.fovy_deg} in the camera map")
        if abs(self._substeps * self.model.opt.timestep * self.layout.rate_hz - 1.0) > 1e-6:
            problems.append(f"{self.layout.rate_hz} Hz is not a whole number of physics steps")
        if problems:
            raise ValueError("config and model differ: " + "; ".join(problems))

    def _pairs_now(self) -> set:
        bodies = self.model.geom_bodyid
        return {tuple(sorted((int(bodies[c.geom1]), int(bodies[c.geom2])))) for c in self.data.contact[:self.data.ncon] if c.exclude == 0}

    def _advance(self, steps: int, collect: bool = False) -> None:
        for _ in range(steps):
            self.data.qfrc_applied[self._arm_dofs] = self.data.qfrc_bias[self._arm_dofs]   # gravity feed-forward, declared
            self._mj.mj_step(self.model, self.data)
            if collect:
                self._touched |= self._pairs_now()
        self._check_stable()
        self._mj.mj_forward(self.model, self.data)

    def _check_stable(self) -> None:
        """MuJoCo resets itself when it diverges and only counts a warning; non-finite state is also a divergence."""
        warning = self._mj.mjtWarning
        for kind in (warning.mjWARN_BADQPOS, warning.mjWARN_BADQVEL, warning.mjWARN_BADQACC):
            if self.data.warning[kind].number:
                raise SimulationError(f"MuJoCo diverged ({kind.name})")
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            raise SimulationError("non-finite joint state")

    def _object(self, name: str) -> Dict[str, Any]:
        body = self.model.body(name).id
        return {"id": body, "qpos": self.model.joint(f"{name}_free").qposadr[0],
                "geoms": np.nonzero(self.model.geom_bodyid == body)[0]}

    def _measure(self) -> Dict[str, BodyState]:
        return {name: BodyState(pose=tuple(float(v) for v in self._pose(o["id"])), lowest_z_m=self._lowest_z(o["geoms"]))
                for name, o in self._objects.items()}

    def _lowest_z(self, geoms: np.ndarray) -> float:
        lowest = []
        for geom in geoms:
            up = self.data.geom_xmat[geom].reshape(3, 3)[2]
            centre, half = self.model.geom_aabb[geom, :3], self.model.geom_aabb[geom, 3:]
            lowest.append(self.data.geom_xpos[geom, 2] + up @ centre - np.abs(up) @ half)
        return float(min(lowest))

    def _pose(self, body: int) -> np.ndarray:
        return np.concatenate([self.data.xpos[body], self.data.xquat[body]])

    def _extrinsics(self, name: str) -> Dict[str, Any]:
        """The camera's optical frame (ROS convention: +z forward, +x right, +y down) in the robot's root body, from the current
        state. A MuJoCo camera looks along its -z with +y up, so the optical frame is the camera frame turned 180 degrees about x.
        Rigid under the root for the base camera; for the head and wrist cameras it depends on the lift and arm pose."""
        camera = self.model.camera(name)
        root_rot = self.data.xmat[self._root].reshape(3, 3)
        optical = self.data.cam_xmat[camera.id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        position = root_rot.T @ (self.data.cam_xpos[camera.id] - self.data.xpos[self._root])
        quaternion = np.zeros(4)
        self._mj.mju_mat2Quat(quaternion, (root_rot.T @ optical).flatten())
        return {"parent_body": self.model.body(self._root).name, "camera_body": self.model.body(int(camera.bodyid[0])).name,
                "position": [float(v) for v in position], "quaternion": [float(v) for v in quaternion],
                "convention": "ROS optical frame (+z forward, +x right, +y down) in the parent body, quaternion wxyz",
                "source": "sim-model", "state": "at the current joint state"}

    def _render(self, name: str, height: int, width: int) -> np.ndarray:
        if (height, width) not in self._renderers:
            self._renderers[height, width] = self._mj.Renderer(self.model, height, width)
        renderer = self._renderers[height, width]
        renderer.update_scene(self.data, camera=name)
        return renderer.render().copy()

    def _observe(self) -> Observation:
        images = {c.observation_key: self._render(c.sim_name, c.height, c.width) for c in self.cameras.cameras}
        privileged = {name: self._pose(o["id"]) for name, o in self._objects.items()}
        privileged.update({f"eef_pose_{side}": self._pose(body) for side, body in self._hands.items()})
        return Observation(images=images, state=self.layout.to_canonical(self.data.qpos[self._qpos]),
                           time_s=float(self.data.time), privileged=privileged)
