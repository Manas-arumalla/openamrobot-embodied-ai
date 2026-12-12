"""TEMPORARY: replaced by AG02 (Tushar). A thin MuJoCo backend on the grocery scene pinned in config/scenes/grocery.yaml.

No task logic here. The scene is loaded from an upperbody-sw checkout ($OA_UPPERBODY_SW, default: next to the embodied-ai checkout)
and is never copied or changed. Based on that checkout's simulation/scenes/grocery/pick.py. (`scenarios.py` `grasp()`, named in the
plan, is not in the pinned checkout.)

The lift is held at its keyframe; the base and wheels are not commanded.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from oa_embodied_ai.gym.interfaces import BodyState, Contact, Observation, SimulationError, TaskState
from oa_embodied_ai.gym.manifest import accepted_model_hashes, load_scene
from oa_embodied_ai.gym.scenarios import Scenario
from oa_embodied_ai.gym.spec import (CHECKOUT_ENV, CameraMap, JointLayout, load_camera_map, load_joint_layout, load_robot_bodies,
                                     upperbody_checkout)

KEYFRAME = "L1000_home"
SETTLE_S = 0.4   # as in pick.py: the base settles on its wheels and the product on the tote
# What the renderer draws (MuJoCo mjtRndFlag). `model`: as the scene defines it (its lights cast shadows; reflective materials).
# `fast`: shadows, reflections and skybox off, 9.5 ms instead of 37 ms per 640x480 image, whatever the size (Apple M1 Pro,
# MuJoCo 4.0.1, 11 Dec 2026; the scene has 994 geoms and 2 shadow-casting lights). The images differ: record and evaluate with
# the same mode. describe() reports it.
RENDER_MODES: Dict[str, Dict[str, bool]] = {
    "model": {},
    "fast": {"mjRND_SHADOW": False, "mjRND_REFLECTION": False, "mjRND_SKYBOX": False},
}


def checkout_path() -> pathlib.Path:
    return upperbody_checkout()


def scene_path() -> pathlib.Path:
    return checkout_path() / load_scene()["scene_file"]


class TempMujocoBackend:
    def __init__(self, layout: Optional[JointLayout] = None, cameras: Optional[CameraMap] = None, render: str = "model") -> None:
        import mujoco

        if render not in RENDER_MODES:
            raise ValueError(f"render must be one of {sorted(RENDER_MODES)}, not {render!r}")
        self.render_mode = render

        self._mj = mujoco
        self.layout = layout or load_joint_layout()
        self.cameras = cameras or load_camera_map()
        pinned = load_scene()["mujoco_version"]
        if mujoco.__version__ != pinned:
            raise RuntimeError(f"MuJoCo {mujoco.__version__} is installed, config/scenes/grocery.yaml pins {pinned}")
        path = scene_path()
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: build the scene (config/scenes/grocery.yaml) or set {CHECKOUT_ENV}")
        self._scene, self._scene_path = load_scene(), path
        self._scene_sha256 = _checked_scene_hash(path, self._scene)
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self._root = self.model.body(load_robot_bodies().root).id   # camera extrinsics are given in the robot's root body
        self._look_up_names()
        self._check_config_matches_model()
        self._renderers: Dict[tuple, Any] = {}
        self._objects: Dict[str, Dict[str, Any]] = {}   # body name -> id, free-joint qpos address, collision geoms
        self._at_reset: Optional[Mapping[str, BodyState]] = None
        self._touched: set = set()   # body pairs in contact during the last _advance()

    # Backend interface
    def reset(self, scenario: Scenario) -> Observation:
        model, data = self.model, self.data
        self._mj.mj_resetDataKeyframe(model, data, model.key(KEYFRAME).id)
        self._objects = {name: self._object(name) for name in scenario.objects}
        for name, pose in scenario.objects.items():
            address = self._objects[name]["qpos"]
            data.qpos[address:address + 7] = pose   # both are xyz + wxyz
        data.ctrl[:] = 0
        data.ctrl[self._actuators] = data.qpos[self._qpos]
        data.ctrl[self._lift_actuator] = data.qpos[self._lift_qpos]
        self._mj.mj_forward(model, data)
        self._advance(int(round(SETTLE_S / model.opt.timestep)))
        data.time = 0.0
        self._at_reset = self._measure()
        return self._observe()

    def step(self, action: np.ndarray) -> Observation:
        if self._at_reset is None:
            raise RuntimeError("step() before reset()")
        self.data.ctrl[self._actuators] = self.layout.to_sim(action)
        self._advance(self._substeps)
        return self._observe()

    def contacts(self) -> List[Contact]:
        """Body pairs in contact at the end of the control step."""
        return self._named(self._pairs_now())

    def contacts_since_last_step(self) -> List[Contact]:
        """Body pairs in contact at any physics step of the last control step (or of the settling after reset), and at its end."""
        return self._named(self._touched | self._pairs_now())

    def _pairs_now(self) -> set:
        bodies = self.model.geom_bodyid
        return {(int(bodies[c.geom1]), int(bodies[c.geom2])) for c in self.data.contact[:self.data.ncon] if c.exclude == 0}

    def _named(self, pairs: set) -> List[Contact]:
        return [Contact(self.model.body(a).name, self.model.body(b).name) for a, b in sorted(pairs)]

    def task_state(self) -> TaskState:
        return TaskState(bodies=self._measure(), at_reset=self._at_reset)

    def model_bytes(self) -> bytes:
        """The bytes of the model this backend loaded (`hashed_model_bytes`), for a dataset's robot-configuration artifact."""
        data = hashed_model_bytes(self._scene_path, self._scene)
        if hashlib.sha256(data).hexdigest() != self._scene_sha256:
            raise RuntimeError(f"{self._scene_path.parent}: the scene or robot file changed on disk after the backend loaded it")
        return data

    def describe(self) -> Dict[str, Any]:
        return {"simulator": "mujoco", "version": self._mj.__version__, "nq": int(self.model.nq), "nv": int(self.model.nv),
                "timestep_s": float(self.model.opt.timestep), "keyframe": KEYFRAME,
                "settle_s": SETTLE_S, "render": self.render_mode, "gravity_feed_forward": "14 arm joints, controller side",
                "stand_in": True, "stand_in_reason": "temporary MuJoCo backend until AG02 is ready",
                "expansion_sha256": self._scene["expansion_sha256"], "model_sha256": self._scene_sha256,
                "upperbody_sw": {"repository": self._scene["repository"], "commit": self._scene["commit"],
                                 "patches": [p["commit"] for p in self._scene.get("patches") or []]},
                "camera_extrinsics": {c.key: self._extrinsics(c.sim_name) for c in self.cameras.cameras},
                # A free key (interfaces.Backend.describe): the root body the extrinsics are given in, in the world frame, at the
                # current state, x, y, z, qw, qx, qy, qz like observation.privileged. The base has a free joint, so it can move.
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
        """A layout or camera map passed in must agree with the scene's model, and the rate must be a whole number of physics steps."""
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

    def _advance(self, steps: int) -> None:
        self._touched = set()   # contacts_since_last_step(): every pair seen during these physics steps
        for _ in range(steps):
            # Gravity feed-forward: controller-side, declared. Same as pick.py; without it the arms sag under the servo gains.
            self.data.qfrc_applied[self._arm_dofs] = self.data.qfrc_bias[self._arm_dofs]
            self._mj.mj_step(self.model, self.data)
            self._touched |= self._pairs_now()   # mj_step's contacts, found at the start of this physics step
        self._check_stable()
        self._mj.mj_forward(self.model, self.data)   # poses and contacts of the final state, not of the last substep's start

    def _check_stable(self) -> None:
        """MuJoCo resets itself to the default pose when it diverges and only counts a warning: don't let the episode go on."""
        warning = self._mj.mjtWarning
        for kind in (warning.mjWARN_BADQPOS, warning.mjWARN_BADQVEL, warning.mjWARN_BADQACC):
            if self.data.warning[kind].number:
                raise SimulationError(f"MuJoCo diverged ({kind.name})")

    def _object(self, name: str) -> Dict[str, Any]:
        """A scenario body must be a free body (its joint named `<body>_free`, as in the grocery scene)."""
        body = self.model.body(name).id
        return {"id": body, "qpos": self.model.joint(f"{name}_free").qposadr[0],
                "geoms": np.nonzero(self.model.geom_bodyid == body)[0]}

    def _measure(self) -> Dict[str, BodyState]:
        return {name: BodyState(pose=tuple(float(v) for v in self._pose(o["id"])), lowest_z_m=self._lowest_z(o["geoms"]))
                for name, o in self._objects.items()}

    def _lowest_z(self, geoms: np.ndarray) -> float:
        """Lowest point of a body, world z, from its geoms' bounding boxes (exact for the box-shaped product)."""
        lowest = []
        for geom in geoms:
            up = self.data.geom_xmat[geom].reshape(3, 3)[2]
            centre, half = self.model.geom_aabb[geom, :3], self.model.geom_aabb[geom, 3:]
            lowest.append(self.data.geom_xpos[geom, 2] + up @ centre - np.abs(up) @ half)
        return float(min(lowest))

    def _pose(self, body: int) -> np.ndarray:
        return np.concatenate([self.data.xpos[body], self.data.xquat[body]])

    def _extrinsics(self, name: str) -> Dict[str, Any]:
        """The camera in the robot's root body at the current state, in the ROS optical frame (conventions.yaml `camera_frame`: +z
        forward, +x right, +y down), quaternion wxyz. MuJoCo's camera looks along -z with +y up, so its frame is turned 180 degrees
        about x. Rigid for the base camera; the head and wrist cameras move with the lift and the arms."""
        camera = self.model.camera(name)
        root_rot = self.data.xmat[self._root].reshape(3, 3)
        position = root_rot.T @ (self.data.cam_xpos[camera.id] - self.data.xpos[self._root])
        quaternion = np.zeros(4)
        optical = self.data.cam_xmat[camera.id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        self._mj.mju_mat2Quat(quaternion, (root_rot.T @ optical).flatten())
        return {"parent_body": self.model.body(self._root).name, "camera_body": self.model.body(int(camera.bodyid[0])).name,
                "position": [float(v) for v in position], "quaternion": [float(v) for v in quaternion], "source": "sim-model"}

    def _render(self, name: str, height: int, width: int) -> np.ndarray:
        if (height, width) not in self._renderers:
            renderer = self._mj.Renderer(self.model, height, width)
            for flag, value in RENDER_MODES[self.render_mode].items():
                renderer.scene.flags[getattr(self._mj.mjtRndFlag, flag)] = value
            self._renderers[height, width] = renderer
        renderer = self._renderers[height, width]
        renderer.update_scene(self.data, camera=name)
        return renderer.render().copy()

    def _observe(self) -> Observation:
        images = {c.observation_key: self._render(c.sim_name, c.height, c.width) for c in self.cameras.cameras}
        privileged = {name: self._pose(o["id"]) for name, o in self._objects.items()}
        privileged.update({f"eef_pose_{side}": self._pose(body) for side, body in self._hands.items()})
        return Observation(images=images, state=self.layout.to_canonical(self.data.qpos[self._qpos]),
                           time_s=float(self.data.time), privileged=privileged)


def hashed_model_bytes(path: pathlib.Path, scene: dict) -> bytes:
    """The bytes `model_sha256` is the hash of: the scene file and the robot file it includes, joined, without XML comments (the
    generator's header varies). Mesh files are not included."""
    robot = (path.parent / pathlib.Path(scene["robot_file"]).name).read_bytes()
    if scene["expansion_sha256"].encode() not in robot:
        raise ValueError(f"{path.parent}: the robot was not generated from expansion {scene['expansion_sha256']}")
    return re.sub(rb"<!--.*?-->", b"", path.read_bytes() + robot, flags=re.DOTALL)


def _checked_scene_hash(path: pathlib.Path, scene: dict) -> str:
    """Hash of `hashed_model_bytes`. Fails if it is not the pinned one."""
    found = hashlib.sha256(hashed_model_bytes(path, scene)).hexdigest()
    accepted = accepted_model_hashes(scene)
    if found not in accepted:
        raise ValueError(f"{path.parent}: the scene or robot file differs from the pinned one (model_sha256 is {found}, "
                         f"config/scenes/grocery.yaml accepts {', '.join(f'{h[:8]} ({where})' for h, where in accepted.items())})")
    return found
