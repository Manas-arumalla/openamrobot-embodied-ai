"""Inverse kinematics of one arm on a MuJoCo model, for the scripted expert. Damped least squares, as in pick.py.

Works on its own MjData, so it never touches the running simulation. The base and the lift are taken as they are at each call.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from oa_embodied_ai.gym.spec import gripper_joints, hand_side

ITERATIONS = 5000   # converges slowly when a joint is at its limit: 400 stopped 2 mm short with joint 6 limited to -42 degrees
DAMPING = 1e-4


class MujocoIk:
    def __init__(self, backend, side: str = "left") -> None:
        """`backend` needs `model`, `data` and `layout`, as TempMujocoBackend has."""
        import mujoco

        self._mj, self._model, self._live = mujoco, backend.model, backend.data
        self._data = mujoco.MjData(backend.model)
        grip = gripper_joints()[side]
        joints = [j for j in backend.layout.joints if hand_side(j.name) == side and j.name != grip]   # the arm, as in expert.py
        self._signs = np.array([j.sign for j in joints], dtype=np.float64)
        self._qpos = np.array([backend.model.joint(j.sim_joint).qposadr[0] for j in joints])
        self._dofs = np.array([backend.model.joint(j.sim_joint).dofadr[0] for j in joints])
        self._hand = backend.model.body(f"openarm_{side}_grasp_frame").id

    def __call__(self, position: np.ndarray, quaternion: np.ndarray, start: np.ndarray, lower: np.ndarray,
                 upper: np.ndarray) -> Tuple[np.ndarray, float, float]:
        mj, model, data = self._mj, self._model, self._data
        data.qpos[:] = self._live.qpos
        joints = np.array(start, dtype=np.float64)
        inverse, difference, turn = np.zeros(4), np.zeros(4), np.zeros(3)
        along, around = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        for iteration in range(ITERATIONS + 1):
            data.qpos[self._qpos] = self._signs * joints
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            move = position - data.xpos[self._hand]
            mj.mju_negQuat(inverse, data.xquat[self._hand])
            mj.mju_mulQuat(difference, quaternion, inverse)
            mj.mju_quat2Vel(turn, difference, 1.0)
            errors = float(np.linalg.norm(move)), float(np.linalg.norm(turn))
            if (errors[0] < 1e-6 and errors[1] < 1e-5) or iteration == ITERATIONS:
                return joints, errors[0], errors[1]
            mj.mj_jacBody(model, data, along, around, self._hand)
            jacobian = np.vstack([along[:, self._dofs], around[:, self._dofs]]) * self._signs
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + DAMPING * np.eye(6), np.concatenate([move, turn]))
            joints = np.clip(joints + step, lower, upper)
