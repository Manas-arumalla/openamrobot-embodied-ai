"""AG07 closed-loop evaluator and the Wilson interval of its verdict. No simulator: FakeBackend. The evaluator tests read the pinned
robot (FakeBackend's layout, the task) and skip without it; the Wilson tests don't."""

import csv
import functools
import json
import pathlib
import platform
import re
import sys
from dataclasses import replace

import numpy as np
import pytest

from oa_embodied_ai.evaluation import gate as g
from oa_embodied_ai.evaluation import machine
from oa_embodied_ai.evaluation.closed_loop import evaluate
from oa_embodied_ai.evaluation.gate import wilson_interval
from oa_embodied_ai.evaluation.trained_policy import (GYM_MANIFEST, INFO, SOURCE_PROFILE, check_trained_on, gym_action,
                                                     read_dataset, split_problems)
from oa_embodied_ai.gym.c9_writer import c9_image_keys, c9_vector, feature_dimensions, lerobot_features
from oa_embodied_ai.gym import splits as s
from oa_embodied_ai.gym.fake import FakeBackend
from oa_embodied_ai.gym.gate import load_gate
from oa_embodied_ai.gym.interfaces import SimulationError
from oa_embodied_ai.gym.scenarios import load_scenarios, scenario_path
from oa_embodied_ai.gym.spec import PICK_LIFT, RobotModelMissing
from oa_embodied_ai.gym.task import MISSED_GRASP, PROHIBITED_COLLISION, load_task
from _robot import TRACKING, robot_missing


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


# --- a trained policy, through C9's names and degrees ---


TRAIN_SET = [{"name": "grocery-pick-lift-train-v2", "split": "train", "count": 10}]


def write_dataset(folder, backend, fps=None, features=None, dimensions="default", model_sha256=None, scenarios=TRAIN_SET):
    """The metadata of a dataset the Gym would record on `backend` (no frames: the evaluator reads only the metadata)."""
    folder = pathlib.Path(folder)
    for name in (INFO, SOURCE_PROFILE, GYM_MANIFEST):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
    feats = features or {k: {**v, "shape": list(v["shape"])} for k, v in lerobot_features(backend.cameras).items()}
    (folder / INFO).write_text(json.dumps({"codebase_version": "v3.0", "fps": fps or backend.layout.rate_hz, "features": feats}))
    if dimensions is not None:
        dims = feature_dimensions() if dimensions == "default" else dimensions
        (folder / SOURCE_PROFILE).write_text(json.dumps({"id": "openamrobot-gym-sim-v1", "dimensions": dims}))
    model = model_sha256 or backend.describe()["model_sha256"]
    manifest = {"data_origin": "synthetic", "scene": {"model_sha256": model}, "embodied_ai_commit": "abc"}
    if scenarios is not None:
        manifest["scenarios"] = scenarios
    (folder / GYM_MANIFEST).write_text(json.dumps(manifest))
    return read_dataset(folder)


class C9Scripted:
    """The Scripted policy's moves, written as a policy trained on C9 data sees them: C9 names, degrees. Records what it got."""

    def __init__(self):
        self.frames = []

    def reset(self, seed):
        self.t = 0

    def act(self, frame):
        self.frames.append(frame)
        self.t += 1
        names = [d["name"] for d in feature_dimensions()["action"]]
        target = dict(zip(names, np.asarray(frame["observation.state"], dtype=np.float64)))
        target["right_joint_4.pos"] = np.degrees(1.5)
        if self.t > 20:
            target["right_gripper.pos"] = 0.0
        if self.t > 40:
            target["right_joint_2.pos"] = np.degrees(1.5)
        return np.array([target[n] for n in names], dtype=np.float32)


def test_a_trained_policy_acts_through_c9_names_and_degrees(sets, tmp_path):
    from oa_embodied_ai.evaluation.trained_policy import C9Policy
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    trained = write_dataset(tmp_path / "ds", backend)
    actor = C9Scripted()
    report = run(backend, lambda: C9Policy(actor, backend.layout, backend.cameras, task.instruction), task, test_set,
                 scenarios=test_set.scenarios[:2], trained_on=trained)
    assert report.summary()["successes"] == 2
    # The fake's toy physics also succeeds with targets clipped at the limits, so check the action itself: C9 degrees in, radians
    # in the robot's order out, every other joint held where it is.
    policy = C9Policy(C9Scripted(), backend.layout, backend.cameras, task.instruction)
    observation = backend.reset(test_set.scenarios[0])
    policy.reset(0)
    action = policy.act(observation)
    joint4 = backend.layout.names.index("openarm_right_joint4")
    assert action[joint4] == pytest.approx(1.5, abs=1e-6)
    others = [i for i in range(backend.layout.dim) if i != joint4]
    assert np.allclose(action[others], np.asarray(observation.state)[others], atol=1e-6)
    frame = actor.frames[0]
    assert set(frame) == set(c9_image_keys(backend.cameras)) | {"observation.state", "task"} and frame["task"] == task.instruction
    assert all(frame[k].dtype == np.uint8 and frame[k].shape == (8, 8, 3) for k in c9_image_keys(backend.cameras))
    manifest = report.manifest
    assert manifest["policy"]["rate_hz"] == backend.layout.rate_hz
    assert manifest["trained_on"]["same_model_as_backend"] is True and manifest["trained_on"]["info_sha256"].startswith("sha256:")


def _renamed(features, old, new):
    return {(new if k == old else k): v for k, v in features.items()}


@pytest.mark.parametrize("change, message", [
    ("camera", "observation.images.head: not in the dataset"),
    ("order", "observation.state: names"),
    ("shape", "observation.images.base: shape"),
    ("units", "names and units"),
    ("no_units", "units: not recorded"),
    ("rate", "rate: the dataset is at 15"),
    ("extra", "policy features this backend does not give"),
])
def test_refuses_a_dataset_whose_features_differ_before_running(sets, tmp_path, change, message):
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    features = {k: {**v, "shape": list(v["shape"])} for k, v in lerobot_features(backend.cameras).items()}
    kwargs = {}
    if change == "camera":
        kwargs["features"] = _renamed(features, "observation.images.head", "observation.images.top")
    elif change == "order":
        names = list(features["observation.state"]["names"])
        names[0], names[1] = names[1], names[0]
        features["observation.state"] = {**features["observation.state"], "names": names}
        kwargs["features"] = features
    elif change == "shape":
        features["observation.images.base"] = {**features["observation.images.base"], "shape": [480, 640, 3]}
        kwargs["features"] = features
    elif change == "units":
        dims = feature_dimensions()
        dims["action"] = [{**d, "unit": "radian"} for d in dims["action"]]
        kwargs["dimensions"] = dims
    elif change == "no_units":
        kwargs["dimensions"] = None
    elif change == "rate":
        kwargs["fps"] = 15
    elif change == "extra":
        features["observation.environment_state"] = {"dtype": "float32", "shape": [7], "names": None}
        kwargs["features"] = features
    trained = write_dataset(tmp_path / "ds", backend, **kwargs)
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        check_trained_on(trained, backend.layout, backend.cameras)
    stepped = []
    backend.step = lambda action: stepped.append(action)
    with pytest.raises(ValueError):
        run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=test_set.scenarios[:1], trained_on=trained)
    assert stepped == []


def test_a_policy_from_another_model_runs_and_says_so(sets, tmp_path):
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    trained = write_dataset(tmp_path / "ds", backend, model_sha256="0" * 64)
    report = run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=test_set.scenarios[:1], trained_on=trained)
    assert report.manifest["trained_on"]["same_model_as_backend"] is False


@pytest.mark.parametrize("scenarios, message", [
    ([{"name": "x-test", "split": "test"}], "recorded on 'test' scenarios (x-test)"),
    (TRAIN_SET + [{"name": "x-test", "split": "test"}], "recorded on 'test' scenarios (x-test)"),
    (None, "split of each scenario set is not recorded"),
    ([{"name": "x"}], "split of each scenario set is not recorded"),
])
def test_refuses_a_dataset_recorded_on_the_split_evaluated(sets, tmp_path, scenarios, message):
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    trained = write_dataset(tmp_path / "ds", backend, scenarios=scenarios)
    stepped = []
    backend.step = lambda action: stepped.append(action)
    with pytest.raises(ValueError, match=re.escape(message)):
        run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=test_set.scenarios[:1], trained_on=trained)
    assert stepped == []


def test_split_check_passes_held_out_and_non_gym_datasets(sets, tmp_path):
    task, test_set, val_set = sets
    backend = FakeBackend(task=task)
    trained = write_dataset(tmp_path / "ds", backend)
    assert split_problems(trained, test_set.split) == [] and split_problems(trained, val_set.split) == []
    assert split_problems(replace(trained, gym_manifest=None), test_set.split) == []   # not recorded in the Gym


def test_gym_action_inverts_c9_vector(sets):
    task, _, _ = sets
    layout = FakeBackend(task=task).layout
    radians = np.random.default_rng(0).uniform(-1.5, 1.5, layout.dim)
    assert np.allclose(gym_action(c9_vector(radians, layout), layout), radians, atol=1e-6)
    with pytest.raises(ValueError, match="returned 15 values"):
        gym_action(np.zeros(15), layout)


def test_on_step_for_sees_every_observation_of_the_episodes_it_asks_for(sets):
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    seen = {}

    def on_step_for(scenario):
        if scenario.id != test_set.scenarios[0].id:
            return None
        seen[scenario.id] = []
        return lambda observation, action: seen[scenario.id].append((sorted(observation.images), action.shape))

    report = run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=test_set.scenarios[:2], on_step_for=on_step_for)
    assert list(seen) == [test_set.scenarios[0].id]
    frames = seen[test_set.scenarios[0].id]
    assert frames and all(keys == sorted(c.observation_key for c in backend.cameras.cameras) for keys, _ in frames)
    assert all(shape == (len(backend.layout.names),) for _, shape in frames)
    assert len(frames) == round(report.episodes[0].outcome.duration_s * backend.layout.rate_hz)   # one per step


def _evaluate_tool(monkeypatch):
    try:
        import mujoco  # noqa: F401   (tools/evaluate.py imports the MuJoCo IK)
    except ImportError:
        robot_missing("MuJoCo is not installed (the `mujoco` extra)")
    pytest.importorskip("av", reason=f"PyAV comes with the `lerobot` extra; CI without it is tracked in {TRACKING}")
    root = pathlib.Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    import importlib
    return importlib.import_module("tools.evaluate")


def test_videos_of_the_first_episodes_one_mp4_per_camera(sets, tmp_path, monkeypatch):
    import av
    tool = _evaluate_tool(monkeypatch)
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    switched = []
    videos = tool.VideoEpisodes(tmp_path, 1, backend.layout.rate_hz, rendering=switched.append)

    def progress(row):
        videos.finish(row)

    first, second = test_set.scenarios[:2]
    run(backend, lambda: Scripted(backend.layout), task, test_set, scenarios=[first, second], on_episode=progress,
        on_step_for=videos.on_step_for)
    assert switched == [True, False]   # rendering on for the video episode only
    assert [w["scenario"] for w in videos.written] == [first.id]
    written = videos.written[0]
    names = sorted(f"videos/{first.id}/{c.observation_key.rsplit('.', 1)[-1]}.mp4" for c in backend.cameras.cameras)
    assert written["files"] == names and not (tmp_path / "videos" / second.id).exists()
    for name in names:
        with av.open(str(tmp_path / name)) as container:
            stream = container.streams.video[0]
            decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
        assert len(decoded) == written["frames"] > 0
        assert stream.average_rate == backend.layout.rate_hz


def test_a_video_episode_without_images_is_an_error(sets, tmp_path, monkeypatch):
    tool = _evaluate_tool(monkeypatch)
    task, test_set, _ = sets
    backend = FakeBackend(task=task)
    videos = tool.VideoEpisodes(tmp_path, 1, backend.layout.rate_hz)
    keep = videos.on_step_for(test_set.scenarios[0])
    from oa_embodied_ai.gym.interfaces import Observation
    blank = Observation(images={c.observation_key: None for c in backend.cameras.cameras}, state=np.zeros(len(backend.layout.names)),
                        time_s=0.0)
    with pytest.raises(RuntimeError, match="did not render"):
        keep(blank, np.zeros(len(backend.layout.names)))


SHA = "sha256:" + "ab" * 32
LOADER = """
class Actor:
    def __init__(self, settings):
        self.settings = settings
    def reset(self, seed):
        pass
    def act(self, frame):
        raise AssertionError("no episode runs in these tests")

def load(**settings):
    return Actor(settings)
"""


class _Stopped(Exception):
    pass


def _test_run(sets, tmp_path, monkeypatch, policy_args=()):
    """tools/evaluate.py main() on the test split with FakeBackend; evaluate() is replaced by a stub that records whether the start
    file was there when the first episode would have run, then stops."""
    tool = _evaluate_tool(monkeypatch)
    task = sets[0]
    (tmp_path / "test_loader.py").write_text(LOADER)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(tool, "make_backend", lambda spec, render, arguments: FakeBackend(task=task))
    monkeypatch.setattr(tool, "open_backend", lambda spec, arguments: FakeBackend(task=task))
    monkeypatch.setattr(tool, "read_dataset", lambda path: None)
    calls = []

    def stub(*args, **kwargs):
        calls.append((tmp_path / "out" / tool.STARTED).exists())
        raise _Stopped

    monkeypatch.setattr(tool, "evaluate", stub)

    def main(policy="test_loader:load"):
        argv = ["--policy", policy, "--split", "test", "--final", "--out", str(tmp_path / "out"), "--videos", "0"]
        if policy not in tool.SCRIPTED:
            argv += ["--trained-on", str(tmp_path / "ds"), *[a for item in policy_args for a in ("--policy-arg", item)]]
        return tool.main(argv)

    return tool, main, calls


@pytest.mark.parametrize("policy_args, got", [
    ((), "None"),
    (('checkpoint_sha256="ab"',), "'ab'"),
    ((f'checkpoint_sha256="{SHA.upper()}"',), repr(SHA.upper())),
    ((f'checkpoint_sha256="{SHA[:-2]}"',), repr(SHA[:-2])),   # 62 hex digits
])
def test_a_test_run_refuses_a_trained_policy_without_its_checkpoint_sha256(sets, tmp_path, monkeypatch, capsys, policy_args, got):
    tool, main, calls = _test_run(sets, tmp_path, monkeypatch, policy_args)
    with pytest.raises(SystemExit) as error:
        main()
    err = capsys.readouterr().err
    assert error.value.code == 2 and "checkpoint_sha256" in err and f"got {got}" in err
    assert calls == [] and not (tmp_path / "out" / tool.STARTED).exists()   # refused before any episode, and no start file


@pytest.mark.parametrize("sha", [SHA, SHA.removeprefix("sha256:")])   # the training code writes the bare hexdigest
def test_a_test_run_writes_its_start_file_before_the_first_episode(sets, tmp_path, monkeypatch, sha):
    tool, main, calls = _test_run(sets, tmp_path, monkeypatch, (f'checkpoint_sha256="{sha}"',))
    with pytest.raises(_Stopped):
        main()
    assert calls == [True]
    started = json.loads((tmp_path / "out" / tool.STARTED).read_text())
    assert started["checkpoint_sha256"] == sha and started["label"] == "test_loader:load" and started["scenarios"] == 100
    assert started["scenario_set"] == sets[1].name and started["started_at"].endswith("+00:00")
    assert started["embodied_ai_commit"] and "--final" in started["command"]


def test_a_test_run_that_started_is_not_run_again_in_the_same_folder(sets, tmp_path, monkeypatch, capsys):
    tool, main, calls = _test_run(sets, tmp_path, monkeypatch, (f'checkpoint_sha256="{SHA}"',))
    with pytest.raises(_Stopped):
        main()   # a run that stops before its report
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and "a test run started here" in capsys.readouterr().err
    assert calls == [True]   # the second run never reached an episode


def test_the_expert_and_holding_still_need_no_checkpoint_but_write_the_start_file(sets, tmp_path, monkeypatch):
    tool, main, calls = _test_run(sets, tmp_path, monkeypatch)
    with pytest.raises(_Stopped):
        main("hold")
    assert calls == [True] and json.loads((tmp_path / "out" / tool.STARTED).read_text())["checkpoint_sha256"] is None


def test_the_start_file_is_created_never_replaced(tmp_path, monkeypatch):
    tool = _evaluate_tool(monkeypatch)
    tool.start_test_run(tmp_path / "out", {"label": "first"})
    with pytest.raises(FileExistsError):
        tool.start_test_run(tmp_path / "out", {"label": "second"})
    assert json.loads((tmp_path / "out" / tool.STARTED).read_text()) == {"label": "first"}


def test_the_report_names_the_machine_it_ran_on(sets, tmp_path, monkeypatch):
    tool, task = _evaluate_tool(monkeypatch), sets[0]
    monkeypatch.setattr(tool, "open_backend", lambda spec, arguments: FakeBackend(task=task))
    assert tool.main(["--policy", "hold", "--split", "val", "--count", "1", "--videos", "0", "--out", str(tmp_path)]) == 0
    found = json.loads((tmp_path / "report.json").read_text())["manifest"]["machine"]
    import mujoco
    assert (found["numpy"], found["mujoco"], found["python"]) == (np.__version__, mujoco.__version__, platform.python_version())
    assert found["os"] and found["architecture"] == platform.machine() and found["cpu"]
    assert platform.node() not in json.dumps(found) or not platform.node()   # nobody's host name in a posted report


def test_the_report_is_written_when_the_machine_cannot_be_read(sets, tmp_path, monkeypatch):
    tool, task = _evaluate_tool(monkeypatch), sets[0]
    monkeypatch.setattr(tool, "open_backend", lambda spec, arguments: FakeBackend(task=task))

    def broken():
        raise RuntimeError("no such device")

    monkeypatch.setattr(tool, "machine_details", broken)
    assert tool.main(["--policy", "hold", "--split", "val", "--count", "1", "--videos", "0", "--out", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["manifest"]["machine"] is None and report["manifest"]["machine_error"] == "RuntimeError: no such device"
    assert report["episodes"] == 1 and (tmp_path / "episodes.csv").is_file()


def test_the_renderer_is_the_one_that_drew_the_images_and_null_without_one():
    mujoco = pytest.importorskip("mujoco")
    try:
        context = mujoco.GLContext(16, 16)
        context.make_current()
    except Exception as error:
        pytest.skip(f"no OpenGL context on this machine: {error}")
    from OpenGL import GL
    try:
        found = machine.machine_details()["renderer"]
        assert found == {"device": GL.glGetString(GL.GL_RENDERER).decode(), "driver": GL.glGetString(GL.GL_VERSION).decode()}
    finally:
        context.free()
    assert machine.machine_details()["renderer"] is None


def test_unreadable_machine_facts_do_not_cost_the_report(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("not readable")

    monkeypatch.setattr("builtins.open", broken)
    monkeypatch.setitem(sys.modules, "OpenGL", None)   # as if PyOpenGL were not installed
    monkeypatch.setitem(sys.modules, "torch", None)
    details = machine.machine_details()
    assert details["renderer"] is None and details["torch"] is None and details["cuda_device"] is None and details["numpy"]


def test_evaluation_imports_no_simulator_or_learning_framework():
    source = "".join(p.read_text() for p in (pathlib.Path(g.__file__).parent).glob("*.py"))
    for name in ("mujoco", "torch", "lerobot"):
        assert f"import {name}" not in source and f"from {name}" not in source
