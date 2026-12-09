"""AG07 closed-loop evaluator and the Wilson interval of its verdict. No simulator: FakeBackend."""

import csv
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
from oa_embodied_ai.gym.task import MISSED_GRASP, PROHIBITED_COLLISION, load_task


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

TASK = replace(load_task(), max_episode_s=4.0)   # the fake succeeds in about 2 s
TEST_SET = load_scenarios(scenario_path(TASK.name, s.TEST))
VAL_SET = load_scenarios(scenario_path(TASK.name, s.VAL))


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
        target[self.index["right_joint_4"]] = 1.5
        if self.t > 20 and not self.skip_close:
            target[self.index["right_gripper"]] = 0.0
        if self.t > 40:
            target[self.index["right_joint_2"]] = 1.5
        if self.hit_shelf:
            target[self.index["left_joint_1"]] = -1.5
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


def run(backend, make_policy, scenario_set=TEST_SET, **kwargs):
    return evaluate(backend, make_policy, scenario_set, TASK, backend.layout, load_gate(), "scripted", **kwargs)


def test_full_test_set_passes_with_its_interval():
    backend = FakeBackend(task=TASK)
    calls = []
    report = run(backend, lambda: calls.append(1) or Scripted(backend.layout))
    assert len(calls) == 100   # a fresh policy per episode
    assert report.verdict.result == g.PASS and report.verdict.reasons == []
    summary = report.summary()
    assert (summary["successes"], summary["judged"], summary["success_rate"]) == (100, 100, 1.0)
    assert summary["success_interval_95"] == pytest.approx(list(wilson_interval(100, 100)))
    assert summary["distribution"] == "in-distribution held-out"
    assert [e.scenario for e in report.episodes] == [x.id for x in TEST_SET.scenarios]   # file order


def test_counts_failure_categories_and_where_they_happened():
    backend = FakeBackend(task=TASK)
    policies = iter([Scripted(backend.layout), Scripted(backend.layout, skip_close=True), Scripted(backend.layout, hit_shelf=True),
                     Scripted(backend.layout), Scripted(backend.layout, skip_close=True)])
    chosen = TEST_SET.scenarios[:5]
    report = run(backend, policies.__next__, scenarios=chosen)
    summary = report.summary()
    assert (summary["successes"], summary["episodes"]) == (2, 5) and summary["success_rate"] == pytest.approx(0.4)
    assert summary["failures"] == {MISSED_GRASP: 2, PROHIBITED_COLLISION: 1}
    assert summary["prohibited_collisions"]["total"] == 1
    assert summary["prohibited_collisions"]["scenarios"] == [chosen[2].id]
    assert summary["prohibited_collisions"]["pairs"] == {chosen[2].id: ["openarm_left_link4 / world"]}
    assert summary["joint_limit_violations"] == {"total": 0, "scenarios": [], "joints": {}}
    assert report.verdict.result == g.INCOMPLETE and "5 episodes < 100 required" in report.verdict.reasons


def test_a_simulation_error_is_invalid_not_a_failure():
    broken = TEST_SET.scenarios[3].id
    backend = BreaksOn(broken, task=TASK)
    report = run(backend, lambda: Scripted(backend.layout))
    summary = report.summary()
    assert summary["invalid"] == {broken: f"scenario {broken}: diverged"}
    assert (summary["episodes"], summary["judged"], summary["successes"]) == (100, 99, 99)
    assert summary["failures"] == {}   # neither a success nor a failure
    # 99 of 99 judged would pass, but an invalid episode can't be left out: the verdict stays INCOMPLETE.
    assert report.verdict.result == g.INCOMPLETE
    assert any("invalid" in r for r in report.verdict.reasons)


def test_val_is_never_a_pass():
    backend = FakeBackend(task=TASK)
    report = run(backend, lambda: Scripted(backend.layout), scenario_set=VAL_SET)
    assert report.summary()["successes"] == len(VAL_SET.scenarios)
    assert report.verdict.result == g.INCOMPLETE and any("not a test set" in r for r in report.verdict.reasons)
    assert report.distribution.startswith("in-distribution validation")


def test_a_full_test_set_can_fail():
    backend = FakeBackend(task=TASK)
    report = run(backend, lambda: Scripted(backend.layout, skip_close=True))
    assert report.verdict.result == g.FAIL and report.summary()["failures"] == {MISSED_GRASP: 100}


def test_scenarios_must_come_from_the_set():
    backend = FakeBackend(task=TASK)
    with pytest.raises(KeyError):
        run(backend, lambda: Scripted(backend.layout), scenarios=VAL_SET.scenarios[:1])


def test_writes_report_episodes_and_manifest(tmp_path):
    broken = TEST_SET.scenarios[0].id
    backend = BreaksOn(broken, task=TASK)
    chosen = TEST_SET.scenarios[:3]
    report = run(backend, lambda: Scripted(backend.layout), scenarios=chosen,
                 policy_settings={"checkpoint": "none", "temporal_ensembling": False}, extra_stand_ins=["policy: a test"])
    report.write(tmp_path / "out")
    data = json.loads((tmp_path / "out" / "report.json").read_text())
    assert data["verdict"] == g.INCOMPLETE and data["label"] == "scripted" and data["scenario_set"] == TEST_SET.name
    assert data["invalid"] == {broken: f"scenario {broken}: diverged"}
    manifest = data["manifest"]
    assert manifest["policy"] == {"label": "scripted", "settings": {"checkpoint": "none", "temporal_ensembling": False}}
    assert manifest["scenarios"][0]["sha256"] == TEST_SET.sha256 and manifest["scenarios_run"] == 3
    assert "policy: a test" in manifest["stand_ins"] and manifest["gate"]["heldout_episodes"] == 100
    with open(tmp_path / "out" / "episodes.csv") as file:
        rows = list(csv.DictReader(file))
    assert [r["scenario"] for r in rows] == [x.id for x in chosen]
    assert (rows[0]["valid"], rows[0]["success"], rows[0]["invalid"]) == ("False", "", f"scenario {broken}: diverged")
    assert (rows[1]["valid"], rows[1]["success"], rows[1]["clipped_actions"]) == ("True", "True", "0")


def test_evaluation_imports_no_simulator_or_learning_framework():
    source = "".join(p.read_text() for p in (pathlib.Path(g.__file__).parent).glob("*.py"))
    for name in ("mujoco", "torch", "lerobot"):
        assert f"import {name}" not in source and f"from {name}" not in source
