"""The two seams of the Gym: `Backend` (a simulator running the task) and `Policy` (whatever chooses actions).

The scripted expert and the evaluator use only these. A MuJoCo backend (the temporary one, then AG02), a later Isaac Lab backend and
a trained ACT checkpoint plug in by implementing them; nothing else changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Protocol, Tuple, runtime_checkable

import numpy as np

from oa_embodied_ai.gym.scenarios import Scenario
from oa_embodied_ai.gym.spec import CameraMap, JointLayout


class SimulationError(RuntimeError):
    """The simulation broke down (diverged, non-finite values). The episode is invalid: neither a success nor a policy failure."""


@dataclass(frozen=True)
class Observation:
    """One observation. Images under `observation.images.<camera name>` in camera-map order; state is canonical radians in layout order.

    `privileged` is simulator truth: the pose of every body in `scenario.objects`, under the body's name, and `eef_pose_left` and
    `eef_pose_right`; each x, y, z, qw, qx, qy, qz in the world frame. The scripted expert may read it. Learned policies and the
    dataset's policy inputs must never use it.
    """

    images: Dict[str, np.ndarray]
    state: np.ndarray
    time_s: float
    privileged: Mapping[str, np.ndarray] = field(default_factory=dict)
    instruction: str = ""   # the task's instruction. Set by the episode loop (rollout.py) for the policy; backends leave it empty


@dataclass(frozen=True)
class Contact:
    """One contact between two bodies, by body name."""

    body_a: str
    body_b: str


@dataclass(frozen=True)
class BodyState:
    """What the backend measures about one object body."""

    pose: Tuple[float, ...]   # x, y, z, qw, qx, qy, qz in the world frame
    lowest_z_m: float         # lowest point of the body's collision geometry, world z


@dataclass(frozen=True)
class TaskState:
    """What the backend measures, for every body in `scenario.objects`. It knows nothing about the task: judgements (grasped, lifted,
    success) are made in task.py from these values and the contacts, the same for every backend."""

    bodies: Mapping[str, BodyState]     # now
    at_reset: Mapping[str, BodyState]   # when reset() returned


@dataclass(frozen=True)
class StepRecord:
    """What is kept per step for outcome checks and reports: no images."""

    time_s: float
    state: np.ndarray
    action: np.ndarray
    contacts: Tuple[Contact, ...]
    task: TaskState
    clipped: bool = False   # the policy asked for more than the joint limits allow
    touched: Tuple[Contact, ...] = ()   # contacts_since_last_step(): what touched during the step; prohibited collisions use it


@runtime_checkable
class Backend(Protocol):
    """A simulator running the task. Must pass `oa_embodied_ai.gym.conformance.check_backend`."""

    layout: JointLayout
    cameras: CameraMap

    def reset(self, scenario: Scenario) -> Observation:
        """Start an episode with each body in `scenario.objects` at its pose; other bodies keep the scene's pose. Never sample poses
        here; derive any noise from `scenario.seed`. The same scenario gives the same episode."""

    def step(self, action: np.ndarray) -> Observation:
        """Apply one joint position target (canonical radians, layout order) for 1 / layout.rate_hz seconds.
        Raises SimulationError if the simulation diverges."""

    def contacts(self) -> List[Contact]:
        """Body pairs in contact at the current state, the end of the last control step. The grasp and support checks use these."""

    def contacts_since_last_step(self) -> List[Contact]:
        """Every body pair in contact at any physics step since the last step() or reset(), and those of contacts(). A touch shorter
        than one control step is in it, so prohibited collisions use these."""

    def task_state(self) -> TaskState:
        """The state of every body in `scenario.objects`, now and at reset."""

    def describe(self) -> Dict[str, Any]:
        """Facts for the manifest. `check_backend` requires these keys:
        - `stand_in` (bool): the backend itself is temporary; `stand_in_reason` says why.
        - `expansion_sha256`, `model_sha256` and `upperbody_sw` (`repository`, `commit`, `patches`): the robot and scene it loaded. A
          verdict without them is INCOMPLETE (`evaluation.gate.judge`).
        - `keyframe`: the start state of `reset()`; it must be the task's `start_keyframe`.
        `camera_extrinsics` is optional: per camera key, `parent_body` (the robot's root body), `position` (m) and `quaternion` (wxyz)
        of the camera in it, at the current state, in the camera frame of conventions.yaml. Other keys are free (simulator version,
        model size)."""

    def close(self) -> None:
        """Release simulator resources."""


@runtime_checkable
class Policy(Protocol):
    """Chooses actions: the scripted expert, a replay of recorded actions, or a trained policy.

    A policy that needs `observation.privileged` sets `uses_privileged = True`; otherwise the rollout hides it.
    """

    def reset(self, seed: int) -> None:
        """Called once per episode, after the backend's reset. `seed` is for the policy's own randomness; it is not the scenario's seed."""

    def act(self, observation: Observation) -> np.ndarray:
        """A joint position target in canonical radians, layout order."""


@dataclass
class Episode:
    """A finished rollout: the scenario and the per-step records."""

    scenario: Scenario
    records: List[StepRecord] = field(default_factory=list)
