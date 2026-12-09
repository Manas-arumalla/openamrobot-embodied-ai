"""The scripted expert without a simulator: plan, limits, gripper sign and what happens when the arm cannot reach."""

import math
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from oa_embodied_ai.gym.expert import PHASES, ScriptedExpert, load_expert_config
from oa_embodied_ai.gym.interfaces import Observation
from oa_embodied_ai.gym.spec import load_joint_layout

LAYOUT = load_joint_layout()


class RecordingIk:
    """Answers every request with the start joints and keeps the requested poses."""

    def __init__(self, error=0.0):
        self.error, self.calls = error, []

    def __call__(self, position, quaternion, start, lower, upper):
        self.calls.append((np.array(position), np.array(quaternion)))
        return np.clip(start, lower, upper), self.error, 0.0


def observation(yaw=0.2):
    pose = np.array([0.75, 0.1, 0.895, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    return Observation(images={}, state=np.zeros(LAYOUT.dim), time_s=0.0, privileged={"target_product": pose})


def play(expert, steps):
    return np.array([expert.act(observation()) for _ in range(steps)])


def test_plan_goes_through_every_phase_and_then_holds():
    expert = ScriptedExpert(LAYOUT, RecordingIk())
    actions = play(expert, 400)
    assert list(dict.fromkeys(expert.phases)) == list(PHASES) and expert.plan_error is None
    assert len(expert.phases) == round(sum(expert.config.phase_s.values()) * LAYOUT.rate_hz)
    assert np.all(actions[len(expert.phases) - 1:] == actions[-1])


def test_gripper_is_open_until_the_hand_is_at_the_product():
    expert = ScriptedExpert(LAYOUT, RecordingIk())
    grip = play(expert, 291)[:, LAYOUT.names.index("left_gripper")]
    close = expert.phases.index("close")
    assert np.all(grip[:close] == expert.config.open_rad) and np.all(grip[close:] == 0.0)


def test_hand_approaches_square_to_the_product_and_raises_straight_up():
    ik = RecordingIk()
    ScriptedExpert(LAYOUT, ik).act(observation(yaw=0.2))
    cfg = load_expert_config()
    positions = np.array([p for p, _ in ik.calls[1:]])   # the first call is the via pose
    grasp = np.array([0.75, 0.1, 0.895 + cfg.grasp_above_centre_m])
    np.testing.assert_allclose(positions[0], grasp - cfg.approach_distance_m * np.array([math.cos(0.2), math.sin(0.2), 0]), atol=1e-9)
    np.testing.assert_allclose(positions[20], grasp, atol=1e-9)
    np.testing.assert_allclose(positions[-1], grasp + [0, 0, cfg.raise_m], atol=1e-9)
    assert all(np.allclose(q, [math.cos(0.1), 0, 0, math.sin(0.1)]) for _, q in ik.calls[1:])


def test_actions_stay_inside_tighter_limits_and_the_other_arm_holds():
    config = replace(load_expert_config(), joint_limits_deg={"left_joint_6": [-20, 40]})
    actions = play(ScriptedExpert(LAYOUT, RecordingIk(), config), 291)
    assert actions[:, LAYOUT.names.index("left_joint_6")].min() >= math.radians(-20)
    assert np.all(actions >= LAYOUT.lower) and np.all(actions <= LAYOUT.upper)
    assert np.all(actions[:, 8:] == 0.0)


def test_out_of_reach_holds_still_and_says_why():
    expert = ScriptedExpert(LAYOUT, RecordingIk(error=0.02))
    assert np.all(play(expert, 5) == 0.0)
    assert expert.plan_error == "via: out of reach by 20.0 mm, 0.000 rad"
    expert.reset(0)
    assert expert.plan_error is None


def test_bad_config_is_refused():
    config = load_expert_config()
    with pytest.raises(ValueError, match="not supported"):
        replace(config, side="right")
    with pytest.raises(ValueError, match="phase_s"):
        replace(config, phase_s={"via": 1.0})
    with pytest.raises(ValueError, match="unknown joint"):
        ScriptedExpert(LAYOUT, RecordingIk(), replace(config, joint_limits_deg={"left_joint_9": [0, 1]}))


def test_expert_does_not_import_mujoco():
    code = "import sys, oa_embodied_ai.gym.expert; sys.exit('mujoco' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
