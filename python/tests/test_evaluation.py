"""AG07 closed-loop evaluator and the Wilson interval of its verdict. No simulator: FakeBackend. The evaluator tests read the pinned
robot (FakeBackend's layout, the task) and skip without it; the Wilson tests don't."""

import csv
import functools
import json
import pathlib
from dataclasses import replace

import numpy as np
import pytest

from oa_embodied_ai.evaluation import gate as g
from oa_embodied_ai.evaluation.closed_loop import evaluate
from oa_embodied_ai.evaluation.gate import wilson_interval
from oa_embodied_ai.gym import splits as s
from oa_embodied_ai.gym.fake import FakeBackend
from oa_embodied_ai.gym.gate import load_gate
from oa_embodied_ai.gym.interfaces import SimulationError
from oa_embodied_ai.gym.scenarios import load_scenarios, scenario_path
from oa_embodied_ai.gym.spec import PICK_LIFT, RobotModelMissing
from oa_embodied_ai.gym.task import MISSED_GRASP, PROHIBITED_COLLISION, load_task
from _robot import robot_missing


def test_wilson_interval_known_values():
    low, high = wilson_interval(80, 100)
    assert low == pytest.approx(0.7112, abs=1e-4) and high == pytest.approx(0.8666, abs=1e-4)
    # At 0/n and n/n the far bound is z^2 / (n + z^2) from the edge (z = 1.95996 at 95 %).
    z2 = 1.959964 ** 2
    assert wilson_interval(0, 10) == pytest.approx((0.0, z2 / (10 + z2)), abs=1e-6)
    assert wilson_interval(10, 10) == pytest.approx((10 / (10 + z2), 1.0), abs=1e-6)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert wilson_interval(80, 100, 0.99)[0] < low   # wider at higher confidence


def test_wilson_interval_rejects_bad_input():
    for successes, n in ((-1, 10), (11, 10), (0, -1)):
        with pytest.raises(ValueError):
            wilson_interval(successes, n)
    with pytest.raises(ValueError):
        wilson_interval(1, 2, confidence=1.0)


# --- the evaluator, on FakeBackend ---


@functools.lru_cache(maxsize=None)
def _setup():
    task = replace(load_task(PICK_LIFT), max_episode_s=4.0)   # the fake succeeds in about 2 s
    return task, load_scenarios(scenario_path(task.name, s.TEST)), load_scenarios(scenario_path(task.name, s.VAL))


@pytest.fixture
def sets():
    """(task, test set, val set); skips when the pinned robot is missing (tests/_robot.py)."""
    try:
        return _setup()
    except RobotModelMissing as missing:
        robot_missing(str(missing))


class Scripted:
    """Reach, close, lift, as the fake's toy physics needs. `skip_close` misses the grasp; `hit_shelf` drives the left arm into it."""

    def __init__(self, layout, skip_close=False, hit_shelf=False):
        self.index = {n: i for i, n in enumerate(layout.names)}
        self.skip_close, self.hit_shelf = skip_close, hit_shelf

    def reset(self, seed):
        self.t = 0

    def act(self, observation):
        self.t += 1
        target = np.asarray(observation.state).copy()
        target[self.index["openarm_right_joint4"]] = 1.5
        if self.t > 20 and not self.skip_close:
            target[self.index["openarm_right_finger_joint1"]] = 0.0
        if self.t > 40:
            target[self.index["openarm_right_joint2"]] = 1.5
        if self.hit_shelf:
            target[self.index["openarm_left_joint1"]] = -1.5
        return target


class BreaksOn(FakeBackend):
    """Raises SimulationError on one scenario, as a diverging simulator would."""

    def __init__(self, scenario_id, **kwargs):
        super().__init__(**kwargs)
        self.broken = scenario_id

    def step(self, action):
        if self._scenario.id == self.broken:
            raise SimulationError(f"scenario {self.broken}: diverged")
        return super().step(action)


class Anonymous(FakeBackend):
    """A backend whose describe() does not say which robot and scene it ran."""

    def describe(self):
        info = dict(super().describe())
        for key in ("expansion_sha256", "model_sha256", "upperbody_sw"):
            info.pop(key)
        return info


class DescribesOnlyAfterReset(FakeBackend):
    """A backend whose describe() is only meaningful at a state, as camera poses in a simulator are."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.was_reset = False

    def reset(self, scenario):
        self.was_reset = True
        return super().reset(scenario)

    def describe(self):
        assert self.was_reset, "describe() read before any reset"
        return super().describe()


def run(backend, make_policy, task, scenario_set, **kwargs):
    return evaluate(backend, make_policy, scenario_set, task, backend.layout, load_gate(task.name), "scripted", **kwargs)


def test_full_test_set_passes_with_its_interval(sets):
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    calls = []
    report = run(backend, lambda: calls.append(1) or Scripted(backend.layout), task, test_set)
    assert len(calls) == 100   # a fresh policy per episode
    assert report.verdict.result == g.PASS and report.verdict.reasons == []
    summary = report.summary()
    assert (summary["successes"], summary["judged"], summary["success_rate"]) == (100, 100, 1.0)
    assert summary["success_interval_95"] == pytest.approx(list(wilson_interval(100, 100)))
    assert summary["distribution"] == "in-distribution held-out"
    assert [e.scenario for e in report.episodes] == [x.id for x in test_set.scenarios]   # file order


def test_counts_failure_categories_and_where_they_happened(sets):
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    policies = iter([Scripted(backend.layout), Scripted(backend.layout, skip_close=True), Scripted(backend.layout, hit_shelf=True),
                     Scripted(backend.layout), Scripted(backend.layout, skip_close=True)])
    chosen = test_set.scenarios[:5]
    report = run(backend, policies.__next__, task, test_set, scenarios=chosen)
    summary = report.summary()
    assert (summary["successes"], summary["episodes"]) == (2, 5) and summary["success_rate"] == pytest.approx(0.4)
    assert summary["failures"] == {MISSED_GRASP: 2, PROHIBITED_COLLISION: 1}
    assert summary["prohibited_collisions"]["total"] == 1
    assert summary["prohibited_collisions"]["scenarios"] == [chosen[2].id]
    assert summary["prohibited_collisions"]["pairs"] == {chosen[2].id: ["openarm_left_link4 / world"]}
    assert summary["joint_limit_violations"] == {"total": 0, "scenarios": [], "joints": {}}
    assert report.verdict.result == g.INCOMPLETE and "5 episodes < 100 required" in report.verdict.reasons


def test_a_simulation_error_is_invalid_not_a_failure(sets):
    task, test_set, _ = sets
    broken = test_set.scenarios[3].id
    backend = BreaksOn(broken, task=task)
    report = run(backend, lambda: Scripted(backend.layout), task, test_set)
    summary = report.summary()
    assert summary["invalid"] == {broken: f"scenario {broken}: diverged"}
    assert (summary["episodes"], summary["judged"], summary["successes"]) == (100, 99, 99)
    assert summary["failures"] == {}   # neither a success nor a failure
    # 99 of 99 judged would pass, but an invalid episode can't be left out: the verdict stays INCOMPLETE.
    assert report.verdict.result == g.INCOMPLETE
    assert any("invalid" in r for r in report.verdict.reasons)


def test_val_is_never_a_pass(sets):
    task, _, val_set = sets
    backend = FakeBackend(task=task)
    report = run(backend, lambda: Scripted(backend.layout), task, val_set)
    assert report.summary()["successes"] == len(val_set.scenarios)
    assert report.verdict.result == g.INCOMPLETE and any("not a test set" in r for r in report.verdict.reasons)
    assert report.distribution.startswith("in-distribution validation")


def test_a_full_test_set_can_fail(sets):
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    report = run(backend, lambda: Scripted(backend.layout, skip_close=True), task, test_set)
    assert report.verdict.result == g.FAIL and report.summary()["failures"] == {MISSED_GRASP: 100}


def test_no_pass_without_knowing_which_robot_and_scene_ran(sets):
    task, test_set, _ = sets
    backend = Anonymous(task=task)
    report = run(backend, lambda: Scripted(backend.layout), task, test_set)
    assert report.summary()["successes"] == 100   # every episode succeeded, yet the result can't count
    assert report.verdict.result == g.INCOMPLETE
    assert report.verdict.reasons == ["backend facts lack expansion_sha256, model_sha256, upperbody_sw.commit"]


def test_scenarios_must_come_from_the_set(sets):
    task, test_set, val_set = sets
    backend = FakeBackend(task=task)
    with pytest.raises(KeyError):
        run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=val_set.scenarios[:1])


def test_refuses_a_set_of_another_task_or_scene_before_running(sets):
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    calls = []
    policy = lambda: calls.append(1) or Scripted(backend.layout)
    with pytest.raises(ValueError, match="is for task"):
        run(backend, policy, task, replace(test_set, task="another-task"))
    elsewhere = {"name": "another-scene", "robot": "bp000", "model_sha256": "0" * 64}
    with pytest.raises(ValueError, match="were made in scene"):
        run(backend, policy, task, replace(test_set, scene=elsewhere))
    assert calls == []


def test_refuses_a_policy_trained_at_another_rate(sets):
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    rate = backend.layout.rate_hz
    with pytest.raises(ValueError, match="trained at"):
        run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=test_set.scenarios[:1], policy_rate_hz=rate / 2)
    report = run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=test_set.scenarios[:1], policy_rate_hz=rate)
    assert report.manifest["policy"]["rate_hz"] == rate


def test_backend_facts_are_read_at_the_start_state(sets):
    task, test_set, _ = sets
    backend = DescribesOnlyAfterReset(task=task)
    report = run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=test_set.scenarios[:1])
    assert report.summary()["successes"] == 1


def test_writes_report_episodes_and_manifest(sets, tmp_path):
    task, test_set, _ = sets
    broken = test_set.scenarios[0].id
    backend = BreaksOn(broken, task=task)
    chosen = test_set.scenarios[:3]
    report = run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=chosen,
                 policy_settings={"checkpoint": "none", "temporal_ensembling": False}, extra_stand_ins=["policy: a test"])
    report.write(tmp_path / "out")
    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert data["verdict"] == g.INCOMPLETE and data["label"] == "scripted" and data["scenario_set"] == test_set.name
    assert data["invalid"] == {broken: f"scenario {broken}: diverged"}
    manifest = data["manifest"]
    assert manifest["policy"] == {"label": "scripted", "settings": {"checkpoint": "none", "temporal_ensembling": False},
                                  "rate_hz": None}
    assert manifest["scenarios"][0]["sha256"] == test_set.sha256 and manifest["scenarios_run"] == 3
    assert "policy: a test" in manifest["stand_ins"] and manifest["gate"]["heldout_episodes"] == 100
    assert manifest["task"]["name"] == task.name and manifest["task"]["scene"] == task.scene
    assert manifest["backend_info"]["model_sha256"] == backend.describe()["model_sha256"]
    with open(tmp_path / "out" / "episodes.csv") as file:
        rows = list(csv.DictReader(file))
    assert [r["scenario"] for r in rows] == [x.id for x in chosen]
    assert (rows[0]["valid"], rows[0]["success"], rows[0]["invalid"]) == ("False", "", f"scenario {broken}: diverged")
    assert (rows[1]["valid"], rows[1]["success"], rows[1]["clipped_actions"]) == ("True", "True", "0")


def test_evaluation_imports_no_simulator_or_learning_framework():
    source = "".join(p.read_text() for p in (pathlib.Path(g.__file__).parent).glob("*.py"))
    for name in ("mujoco", "torch", "lerobot"):
        assert f"import {name}" not in source and f"from {name}" not in source
