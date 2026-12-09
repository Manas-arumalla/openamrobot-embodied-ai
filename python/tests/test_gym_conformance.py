"""AG00 backend conformance, and the rollout loop end to end on the in-memory backend."""

from dataclasses import replace

import numpy as np
import pytest

from oa_embodied_ai.evaluation import gate as g
from oa_embodied_ai.gym.gate import load_gate
from oa_embodied_ai.gym import splits as s
from oa_embodied_ai.gym.spec import PICK_LIFT
from oa_embodied_ai.gym.conformance import check_backend
from oa_embodied_ai.gym.fake import FakeBackend
from oa_embodied_ai.gym.interfaces import Backend, Contact, Policy, SimulationError, TaskState
from oa_embodied_ai.gym.recording import policy_frame
from oa_embodied_ai.gym.rollout import run_episode
from oa_embodied_ai.gym.scenarios import load_scenarios, sample_scenarios, scenario_path
from oa_embodied_ai.gym.task import MISSED_GRASP, PROHIBITED_COLLISION, evaluate_episode, load_task

from oa_embodied_ai.gym.spec import RobotModelMissing
from _robot import robot_missing

try:
    CHECK_TASK = load_task(PICK_LIFT)
    TRAIN_0 = sample_scenarios(s.TRAIN, 1)[0]
except RobotModelMissing as missing:
    robot_missing(str(missing), module=True)


def test_fake_backend_conforms():
    assert isinstance(FakeBackend(), Backend)
    assert check_backend(FakeBackend, task=CHECK_TASK) == []


class BadlyDescribed(FakeBackend):
    def describe(self):
        info = super().describe()
        return dict(info, stand_in="in-memory", keyframe="L1350_home", model_sha256="")


class OtherScene(FakeBackend):
    def describe(self):
        return dict(super().describe(), model_sha256="f" * 64)


def test_the_backend_must_run_the_tasks_scene():
    problems = check_backend(OtherScene, task=CHECK_TASK)
    assert any("is not a build of the task's scene" in p for p in problems)


def test_describe_must_say_what_ran_and_from_where():
    problems = check_backend(BadlyDescribed, task=CHECK_TASK)
    assert any("stand_in must be a bool" in p for p in problems)
    assert any("keyframe 'L1350_home', the task starts from 'L1000_home'" in p for p in problems)
    assert any("lack model_sha256" in p for p in problems)


class SwappedWrists(FakeBackend):
    def _observe(self):
        obs = super()._observe()
        keys = list(obs.images)
        images = {k: obs.images[k] for k in keys[:2] + [keys[3], keys[2]]}
        return replace(obs, images=images)


class Nondeterministic(FakeBackend):
    def step(self, action):
        return super().step(np.asarray(action) + np.random.uniform(0.0, 0.1))


class WrongTimeStep(FakeBackend):
    def step(self, action):
        obs = super().step(action)
        self._time += 0.01
        return replace(obs, time_s=self._time)


class OutsideLimits(FakeBackend):
    def reset(self, scenario):
        obs = super().reset(scenario)
        self._state[self._index["openarm_left_joint4"]] = -0.5
        return replace(obs, state=self._state.copy())


class SamplesItsOwnPose(FakeBackend):
    def reset(self, scenario):
        return super().reset(sample_scenarios(scenario.split, 1, start=7)[0])


class WrongQuaternionOrder(FakeBackend):
    def _object_pose(self):
        pose = super()._object_pose()
        return pose[[0, 1, 2, 4, 5, 6, 3]]


class MissesABody(FakeBackend):
    """The scenario places a second object, but the backend reports only the task's."""

    def reset(self, scenario):
        return super().reset(replace(scenario, objects={k: v for k, v in scenario.objects.items() if k != "tote"}))


def test_conformance_wants_every_scenario_body_reported():
    tote = (0.75, 0.16, 0.85, 1.0, 0.0, 0.0, 0.0)
    scenarios = [replace(x, objects={**x.objects, "tote": tote}) for x in (sample_scenarios(s.TRAIN, 1) + sample_scenarios(s.VAL, 1))]
    problems = check_backend(MissesABody, scenarios=scenarios, task=CHECK_TASK)
    assert any("privileged tote" in p for p in problems)
    assert any("task state bodies has ['target_product'], the scenario places ['target_product', 'tote']" in p for p in problems)


class NoPrivileged(FakeBackend):
    def _observe(self):
        return replace(super()._observe(), privileged={})


class IgnoresActions(FakeBackend):
    def step(self, action):
        return super().step(self._state)


def swap_arms(values):
    """Swaps the arm joints only: swapped grippers are already outside their limits, because the hands open in opposite directions."""
    values = np.asarray(values)
    return np.concatenate([values[8:15], values[7:8], values[:7], values[15:]])


class SwapsArmsInTheAction(FakeBackend):
    def step(self, action):
        return super().step(swap_arms(action))


class SwapsArmsInStateAndAction(SwapsArmsInTheAction):
    def _observe(self):
        obs = super()._observe()
        return replace(obs, state=swap_arms(obs.state))


class SwappedWristPixels(FakeBackend):
    def _observe(self):
        obs = super()._observe()
        head, base, left, right = obs.images
        return replace(obs, images={**obs.images, left: obs.images[right], right: obs.images[left]})


class ReportsOnlyObjectContacts(FakeBackend):
    def contacts(self):
        return [c for c in super().contacts() if self.task.object_body in (c.body_a, c.body_b)]


class OtherBodyNames(FakeBackend):
    def contacts(self):
        return [Contact("/World/" + c.body_a, "/World/" + c.body_b) for c in super().contacts()]


class WrongHeight(FakeBackend):
    def task_state(self):
        state = super().task_state()   # lowest point at world z 0, now and at reset: far below the product
        return TaskState(*({k: replace(v, lowest_z_m=0.0) for k, v in states.items()} for states in (state.bodies, state.at_reset)))


class WrongStartHeight(FakeBackend):
    def task_state(self):
        state = super().task_state()
        return replace(state, at_reset={k: replace(v, lowest_z_m=0.0) for k, v in state.at_reset.items()})


class KeepsJointsOverReset(FakeBackend):
    def reset(self, scenario):
        left_over = self._state[0]
        super().reset(scenario)
        self._state[0] = left_over
        return self._observe()


@pytest.mark.parametrize("broken, problem", [
    (IgnoresActions, "does not follow its target"),
    (SwapsArmsInTheAction, "does not follow its target"),
    (SwapsArmsInStateAndAction, "arms swapped"),
    (SwappedWristPixels, "cameras swapped"),
    (ReportsOnlyObjectContacts, "no prohibited contact is reported"),
    (OtherBodyNames, "no contact between target_product"),
    (WrongHeight, "does not fit its pose"),
    (WrongStartHeight, "not at its start height"),
    (KeepsJointsOverReset, "second reset"),
])
def test_conformance_catches_wrong_behaviour(broken, problem):
    assert any(problem in p for p in check_backend(broken, task=CHECK_TASK))


def test_conformance_catches_broken_backends():
    assert any("image keys" in p for p in check_backend(SwappedWrists, task=CHECK_TASK))
    assert any("fresh backends" in p for p in check_backend(Nondeterministic, task=CHECK_TASK))
    assert any("time advanced" in p for p in check_backend(WrongTimeStep, task=CHECK_TASK))
    assert any("outside its limits" in p for p in check_backend(OutsideLimits, task=CHECK_TASK))
    assert any("mm from its scenario pose" in p for p in check_backend(SamplesItsOwnPose, task=CHECK_TASK))
    assert any("wxyz" in p for p in check_backend(WrongQuaternionOrder, task=CHECK_TASK))
    assert any("privileged target_product" in p for p in check_backend(NoPrivileged, task=CHECK_TASK))
    assert check_backend(lambda: object(), task=CHECK_TASK) == ["does not implement the Backend interface"]


class ScriptedFakePolicy:
    """Reach, close, lift: what the fake's toy physics needs. Stands in for the expert in these tests."""

    def __init__(self, layout):
        self.layout = layout
        self.index = {n: i for i, n in enumerate(layout.names)}

    def reset(self, seed):
        self.t = 0

    def act(self, observation):
        self.t += 1
        target = np.asarray(observation.state).copy()
        target[self.index["openarm_right_joint4"]] = 1.5
        if self.t > 20:
            target[self.index["openarm_right_finger_joint1"]] = 0.0
        if self.t > 40:
            target[self.index["openarm_right_joint2"]] = 1.5
        return target


class HoldPolicy:
    def reset(self, seed):
        pass

    def act(self, observation):
        return np.asarray(observation.state).copy()


def test_rollout_and_gate_end_to_end_on_the_fake():
    task = replace(load_task(PICK_LIFT), max_episode_s=4.0)
    backend = FakeBackend(task=task)
    policy = ScriptedFakePolicy(backend.layout)
    assert isinstance(policy, Policy)
    outcomes = []
    test_set = load_scenarios(scenario_path(task.name, s.TEST))
    for scenario in test_set.scenarios:
        episode = run_episode(backend, policy, scenario, task)
        outcomes.append(evaluate_episode(episode.records, backend.layout, task, scenario))
    verdict = g.judge(outcomes, load_gate(), test_set, backend_info=backend.describe())
    assert verdict.result == g.PASS and verdict.success_rate == 1.0

    idle = run_episode(backend, HoldPolicy(), TRAIN_0, task)
    assert len(idle.records) == 4.0 * backend.layout.rate_hz   # timed out
    assert evaluate_episode(idle.records, backend.layout, task).failure == MISSED_GRASP


def test_rollout_clips_and_counts_actions_outside_the_limits():
    task = replace(load_task(PICK_LIFT), max_episode_s=0.2)
    backend = FakeBackend(task=task)

    class Wild:
        def reset(self, seed):
            pass

        def act(self, observation):
            return np.full(16, 99.0)

    episode = run_episode(backend, Wild(), TRAIN_0, task)
    assert all(np.all(r.action <= backend.layout.upper) for r in episode.records)
    assert evaluate_episode(episode.records, backend.layout, task).clipped_actions == len(episode.records) == 6
    idle = run_episode(backend, HoldPolicy(), TRAIN_0, task)
    assert evaluate_episode(idle.records, backend.layout, task).clipped_actions == 0


def test_rollout_refuses_a_non_finite_action():
    class Broken(HoldPolicy):
        def act(self, observation):
            return np.full(16, np.nan)

    with pytest.raises(ValueError, match="non-finite"):
        run_episode(FakeBackend(), Broken(), TRAIN_0, load_task(PICK_LIFT))


def test_rollout_stops_when_the_simulation_breaks_down():
    class Diverges(FakeBackend):
        def step(self, action):
            return replace(super().step(action), state=np.full(16, np.nan))

    with pytest.raises(SimulationError):
        run_episode(Diverges(), HoldPolicy(), TRAIN_0, load_task(PICK_LIFT))


def test_a_policy_gets_no_scenario_seed_and_cannot_change_the_recording():
    seeds, frames = [], []

    class Edits(HoldPolicy):
        def reset(self, seed):
            seeds.append(seed)

        def act(self, observation):
            action = super().act(observation)
            observation.state[:] = 7.0
            for image in observation.images.values():
                image[:] = 0
            return action

    scenario = sample_scenarios(s.TEST, 1)[0]
    run_episode(FakeBackend(), Edits(), scenario, replace(load_task(PICK_LIFT), max_episode_s=0.1),
                on_step=lambda obs, action: frames.append(policy_frame(obs, action)), policy_seed=3)
    assert seeds == [3]
    assert all(f["observation.state"].max() < 7.0 and f["observation.images.head_camera"].min() > 0 for f in frames)


def test_the_episode_ends_at_success_and_at_failure():
    task = load_task(PICK_LIFT)
    backend = FakeBackend(task=task)
    good = run_episode(backend, ScriptedFakePolicy(backend.layout), TRAIN_0, task)
    outcome = evaluate_episode(good.records, backend.layout, task)
    assert outcome.success and outcome.steps_to_success == len(good.records) < task.max_episode_s * backend.layout.rate_hz

    class Bumps(FakeBackend):
        def contacts(self):
            return [Contact("openarm_left_link4", "world")] if self._time > 0.09 else []

    bad = run_episode(Bumps(task=task), HoldPolicy(), TRAIN_0, task)
    assert len(bad.records) == 3
    assert evaluate_episode(bad.records, backend.layout, task).failure == PROHIBITED_COLLISION


def test_privileged_state_reaches_only_policies_that_ask_and_never_the_dataset():
    seen, frames = [], []

    class Looks(HoldPolicy):
        def act(self, observation):
            seen.append(set(observation.privileged))
            return super().act(observation)

    class Expert(Looks):
        uses_privileged = True

    task = replace(load_task(PICK_LIFT), max_episode_s=0.034)   # one step
    backend = FakeBackend(task=task)
    for policy in (Looks(), Expert()):
        run_episode(backend, policy, TRAIN_0, task, on_step=lambda obs, action: frames.append((obs, policy_frame(obs, action))))
    assert seen == [set(), {"target_product", "eef_pose_left", "eef_pose_right"}]
    for observation, frame in frames:
        assert observation.privileged   # the recorder sees it, but the frame leaves it out
        assert list(frame) == list(observation.images) + ["observation.state", "action"]
