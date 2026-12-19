"""Scripted expert (RC2-AG03): picks the product with one arm, from the true product pose. Settings are in config/expert.yaml.

It plans once, on the first observation, and then plays the plan back:
home -> via pose -> pre-grasp -> approach -> close -> raise -> hold. The other arm holds still.

No simulator imports: the inverse kinematics is passed in as a function (for MuJoCo, backends/mujoco_ik.py). Approach order and hand
orientation follow simulation/scenes/grocery/pick.py of openamr-upperbody-sw; the via pose and the raise with the arm are added here.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from oa_embodied_ai.gym.interfaces import Observation
from oa_embodied_ai.gym.spec import CONFIG_DIR, PICK_LIFT, JointLayout, choice, gripper_joints, hand_side, load_yaml
from oa_embodied_ai.gym.task import load_task

# (position, quaternion wxyz, start joints, lower, upper) -> (joints, position error in m, rotation error in rad).
# World frame and canonical radians, for the seven joints of one arm.
IkSolver = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, float, float]]

PHASES = ("via", "pregrasp", "approach", "close", "raise")
LINE_POINTS = 21
IK_START = {"left": (-0.5, 0.0, 0.0, 1.6, 0.0, -0.5, 0.0)}   # elbow bent, from pick.py. The right arm is not set up yet


@dataclass(frozen=True)
class ExpertConfig:
    side: str
    via_position: Tuple[float, float, float]
    grasp_above_centre_m: float
    grasp_depth_offset_m: float
    approach_distance_m: float
    raise_m: float
    open_rad: float
    closed_rad: float
    phase_s: Mapping[str, float]
    joint_margin_rad: float
    joint_limits_deg: Mapping[str, Sequence[float]]
    ik_tolerance: Mapping[str, float]
    stand_in: str = ""

    def __post_init__(self) -> None:
        if self.side not in IK_START:
            raise ValueError(f"expert side {self.side!r} is not supported, only {sorted(IK_START)}")
        if set(self.phase_s) != set(PHASES) or min(self.phase_s.values()) <= 0:
            raise ValueError(f"phase_s needs a positive time for each of {PHASES}")
        if not 0.0 <= self.grasp_depth_offset_m < self.approach_distance_m:
            raise ValueError(f"grasp_depth_offset_m must be at least 0 and less than approach_distance_m "
                             f"({self.approach_distance_m}), got {self.grasp_depth_offset_m}")


def load_expert_config(path: pathlib.Path = CONFIG_DIR / "expert.yaml") -> ExpertConfig:
    data = load_yaml(path)
    values = {key: choice(data, key) for key in data["choices"]}   # each states its owner and basis
    return ExpertConfig(**dict(values, via_position=tuple(values["via_position"]), stand_in=data.get("stand_in", "")))


class PlanError(RuntimeError):
    """The arm cannot reach a point of the plan."""


class ScriptedExpert:
    uses_privileged = True

    def __init__(self, layout: JointLayout, ik: IkSolver, config: Optional[ExpertConfig] = None,
                 object_body: Optional[str] = None, gripper_joint: Optional[str] = None) -> None:
        self.layout, self.config, self._ik = layout, config or load_expert_config(), ik
        self.object_body = object_body or load_task(PICK_LIFT).object_body   # the body it picks, by name in observation.privileged
        names = layout.names
        # The hand's gripper joint is read from the robot's controller file; its arm is every other joint of that side in the layout.
        grip = gripper_joint or gripper_joints()[self.config.side]
        arm = [k for k, name in enumerate(names) if hand_side(name) == self.config.side and name != grip]
        if grip not in names or len(arm) != 7:
            raise ValueError(f"the layout has no {self.config.side} arm of 7 joints and gripper {grip}: {names}")
        self._arm, self._grip = np.array(arm), names.index(grip)
        # 0 is closed; open is the hand's own far limit, which is negative on the right.
        self._grip_sign = 1.0 if layout.upper[self._grip] > -layout.lower[self._grip] else -1.0
        self._lower, self._upper = self._limits()
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._plan: Optional[List[np.ndarray]] = None
        self._step = 0
        self.phases: List[str] = []             # the phase of each planned step
        self.plan_error: Optional[str] = None   # why there is no plan; the arm then holds still and the episode times out

    def act(self, observation: Observation) -> np.ndarray:
        if self._plan is None:
            start = self.layout.clip(observation.state)
            try:
                self._plan = self._make_plan(start, np.asarray(observation.privileged[self.object_body]))
            except PlanError as error:
                self.plan_error, self._plan, self.phases = str(error), [start], ["no plan"]
        action = self._plan[min(self._step, len(self._plan) - 1)]
        self._step += 1
        return action.copy()

    def _limits(self) -> Tuple[np.ndarray, np.ndarray]:
        lower, upper = self.layout.lower.copy(), self.layout.upper.copy()
        for name, (low, high) in self.config.joint_limits_deg.items():
            if name not in self.layout.names:
                raise ValueError(f"joint_limits_deg: unknown joint {name}")
            k = self.layout.names.index(name)
            lower[k], upper[k] = max(lower[k], math.radians(low)), min(upper[k], math.radians(high))
        lower, upper = lower[self._arm] + self.config.joint_margin_rad, upper[self._arm] - self.config.joint_margin_rad
        if np.any(lower >= upper):
            raise ValueError("the expert's joint limits leave no range")
        return lower, upper

    def _make_plan(self, start: np.ndarray, object_pose: np.ndarray) -> List[np.ndarray]:
        cfg = self.config
        yaw = _yaw(object_pose[3:])
        ahead, up = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([0.0, 0.0, 1.0])
        # The grasp point: above the product's centre, and back along the approach by grasp_depth_offset_m, so the palm keeps
        # its margin when the product pivots in the grip at lift-off (expert.yaml).
        grasp = object_pose[:3] + cfg.grasp_above_centre_m * up - cfg.grasp_depth_offset_m * ahead
        fractions = np.linspace(0.0, 1.0, LINE_POINTS)
        elbow_bent = np.array(IK_START[cfg.side])
        via = self._solve("via", np.array(cfg.via_position), 0.0, elbow_bent)
        approach = self._line("approach", [grasp - (1 - f) * cfg.approach_distance_m * ahead for f in fractions], yaw, elbow_bent)
        lift = self._line("raise", [grasp + f * cfg.raise_m * up for f in fractions], yaw, approach[-1])
        home = np.clip(start[self._arm], self._lower, self._upper)
        moves = {"via": ([home, via], cfg.open_rad), "pregrasp": ([via, approach[0]], cfg.open_rad),
                 "approach": (approach, cfg.open_rad), "close": ([approach[-1]], cfg.closed_rad), "raise": (lift, cfg.closed_rad)}
        plan = []
        for phase in PHASES:
            points, opening = moves[phase]
            for joints in _smooth(points, int(round(cfg.phase_s[phase] * self.layout.rate_hz))):
                action = start.copy()
                action[self._arm], action[self._grip] = joints, self._grip_sign * opening
                plan.append(action)
                self.phases.append(phase)
        return plan

    def _line(self, phase: str, positions: Sequence[np.ndarray], yaw: float, joints: np.ndarray) -> List[np.ndarray]:
        solved = []
        for position in positions:
            joints = self._solve(phase, position, yaw, joints)
            solved.append(joints)
        return solved

    def _solve(self, phase: str, position: np.ndarray, yaw: float, joints: np.ndarray) -> np.ndarray:
        quaternion = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        start = np.clip(joints, self._lower, self._upper)
        solution, position_error, rotation_error = self._ik(position, quaternion, start, self._lower, self._upper)
        tolerance = self.config.ik_tolerance
        if not (position_error <= tolerance["position_m"] and rotation_error <= tolerance["rotation_rad"]):
            raise PlanError(f"{phase}: out of reach by {position_error * 1000:.1f} mm, {rotation_error:.3f} rad")
        return solution


def _yaw(quaternion: np.ndarray) -> float:
    w, x, y, z = quaternion
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _smooth(points: Sequence[np.ndarray], steps: int) -> np.ndarray:
    """`steps` joint vectors along the points, ending on the last one, with a smooth start and stop."""
    points = np.array(points)
    along = (1 - np.cos(np.pi * np.arange(1, steps + 1) / steps)) / 2 * (len(points) - 1)
    return np.stack([np.interp(along, np.arange(len(points)), column) for column in points.T], axis=1)
