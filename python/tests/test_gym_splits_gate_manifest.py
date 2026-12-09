"""AG00 seed splits, gate verdict and run manifest."""

import functools
import subprocess
from dataclasses import replace

import pytest
import yaml

from oa_embodied_ai.evaluation import gate as g
from oa_embodied_ai.gym.gate import load_gate
from oa_embodied_ai.gym import manifest as m
from oa_embodied_ai.gym import splits as s
from oa_embodied_ai.gym.spec import PICK_LIFT, TASKS_DIR
from oa_embodied_ai.gym.scenarios import ScenarioSet, sample_scenarios
from oa_embodied_ai.gym.spec import (SCENES_DIR, RobotModelMissing, load_camera_map, load_joint_layout, load_yaml, pinned_text,
                                     robot_dir)
from oa_embodied_ai.gym.task import CollisionEvent, EpisodeOutcome, LimitViolation, load_task


def test_train_val_and_test_seeds_never_overlap():
    sets = {split: set(s.seeds(split, 1000)) for split in s.SPLITS}
    assert len(set.union(*sets.values())) == 3000
    assert all(s.split_of(x) == split for split, values in sets.items() for x in values)
    # The edges of the ranges: the last seed of one split is followed by the first of the next.
    assert [s.split_of(x) for x in (2 ** 30 - 1, 2 ** 30, 2 ** 31 - 1, 2 ** 31)] == [s.TRAIN, s.VAL, s.VAL, s.TEST]
    assert s.seeds(s.TEST, 3, start=5) == s.seeds(s.TEST, 8)[5:]


def test_split_errors():
    with pytest.raises(ValueError):
        s.split_of(-1)
    with pytest.raises(ValueError):
        s.split_of(2 ** 32)
    with pytest.raises(ValueError):
        s.seeds("validation", 1)
    with pytest.raises(ValueError):
        s.seeds(s.TRAIN, 2, start=2 ** 30 - 1)


def outcome(success=True, failure=None, collisions=0, limits=0):
    return EpisodeOutcome(success, failure, tuple(CollisionEvent(0, "a", "b") for _ in range(collisions)),
                          tuple(LimitViolation(0, "j", 0.0, 0.0, 1.0) for _ in range(limits)), 1.0, 10.0)


@functools.lru_cache(maxsize=None)
def held_out_set():
    """100 test-split scenarios. Reads the robot's scene, so only the tests that use it skip without the robot."""
    return ScenarioSet("pick", s.TEST, 1, {}, tuple(sample_scenarios(s.TEST, 100)))


# What a backend's describe() says about the robot and scene it ran on; without it a verdict is INCOMPLETE.
RAN_ON = {"expansion_sha256": "e" * 64, "model_sha256": "m" * 64, "upperbody_sw": {"commit": "c" * 40}}


def judge(outcomes, scenario_set=None, backend_info=RAN_ON):
    """Judge the outcomes as the first scenarios of the set."""
    scenario_set = scenario_set or held_out_set()
    return g.judge([replace(o, scenario=x) for o, x in zip(outcomes, scenario_set.scenarios)], load_gate(), scenario_set,
                   backend_info=backend_info)


def test_gate_needs_every_test_scenario_exactly_once():
    good = [replace(outcome(), scenario=x) for x in held_out_set().scenarios]
    gate = load_gate()
    assert g.judge(good, gate, held_out_set(), backend_info=RAN_ON).result == g.PASS
    assert g.judge(good[1:], gate, held_out_set(), backend_info=RAN_ON).result == g.INCOMPLETE
    unknown = g.judge(good, gate, held_out_set())   # no backend facts: which robot and scene is not known
    assert unknown.result == g.INCOMPLETE and any("upperbody_sw.commit" in r for r in unknown.reasons)
    partial = g.judge(good, gate, held_out_set(), backend_info=dict(RAN_ON, upperbody_sw={}))
    assert partial.result == g.INCOMPLETE and partial.reasons == ["backend facts lack upperbody_sw.commit"]
    moved = replace(good[0].scenario, objects=good[1].scenario.objects)   # same ID, other episode (another file version)
    for wrong in (good[0], outcome(), replace(outcome(), scenario=sample_scenarios(s.TRAIN, 1)[0]), replace(outcome(), scenario=moved)):
        with pytest.raises(ValueError):
            g.judge(good[:-1] + [wrong], gate, held_out_set())
    val = ScenarioSet("pick", s.VAL, 1, {}, tuple(sample_scenarios(s.VAL, 100)))
    verdict = judge([outcome()] * 100, val)
    assert verdict.result == g.INCOMPLETE and verdict.success_rate == 1.0
    larger = replace(held_out_set(), scenarios=tuple(sample_scenarios(s.TEST, 120)))
    assert judge([outcome()] * 100, larger).result == g.INCOMPLETE


def test_gate_is_the_r6_proposed_gate():
    gate = load_gate()
    assert (gate.heldout_episodes, gate.min_success_rate, gate.max_prohibited_collisions, gate.max_joint_limit_violations) \
        == (100, 0.80, 0, 0)


def test_gate_pass_fail_incomplete():
    passing = [outcome()] * 80 + [outcome(False, "dropped")] * 20
    assert judge(passing).result == g.PASS
    low = judge([outcome()] * 79 + [outcome(False, "dropped")] * 21)
    assert low.result == g.FAIL and any("success rate" in r for r in low.reasons)
    collided = judge([outcome()] * 99 + [outcome(False, "prohibited_collision", collisions=1)])
    assert collided.result == g.FAIL and collided.prohibited_collisions == 1
    limited = judge([outcome()] * 99 + [outcome(False, "joint_limit_violation", limits=2)])
    assert limited.result == g.FAIL and limited.joint_limit_violations == 2
    short = judge([outcome()] * 10)
    assert short.result == g.INCOMPLETE and short.failures == {}
    assert judge([outcome(False, "dropped")] * 3 + [outcome(False, "missed_grasp")] * 2).failures == \
        {"dropped": 3, "missed_grasp": 2}


def test_manifest_records_the_pin_the_versions_and_every_stand_in():
    scene, layout, cameras, task = m.load_scene(), load_joint_layout(), load_camera_map(), load_task(PICK_LIFT)
    manifest = m.build_manifest(scene, layout, cameras, task, load_gate(), backend="fake")
    assert manifest["scene"]["commit"] == scene["commit"] and len(scene["commit"]) == 40
    assert manifest["dataset"] == {"lerobot_version": "0.6.1", "format": "v3.0"}
    assert manifest["licences"]["lerobot"]["revision"] == "v0.6.1"   # the exporter's, not the scene's
    assert manifest["units"]["joint_position"] == "rad"
    assert manifest["joint_layout"]["dimensions"][0] == "openarm_left_joint1.pos"
    assert [c["key"] for c in manifest["cameras"]][0] == "observation.images.base_camera"
    labels = manifest["stand_ins"]
    assert any(x.startswith("scene:") for x in labels)
    assert any("not calibrated" in x for x in labels)
    assert any(x.startswith("joint layout:") for x in labels)


def test_manifest_drops_stand_in_labels_once_inputs_are_decided():
    scene, layout, cameras, task = m.load_scene(), load_joint_layout(), load_camera_map(), load_task(PICK_LIFT)
    decided_cameras = replace(cameras, cameras=tuple(replace(c, calibration_source="calibration") for c in cameras.cameras),
                              stand_in="")
    manifest = m.build_manifest(dict(scene, stand_in=""), replace(layout, stand_in=""), decided_cameras,
                                replace(task, stand_in=""))
    assert manifest["stand_ins"] == []


FULL = "afd32f8a9a3bfcd29c8fb8130530d5350a4f7d70"
LICENCES = "licences: {a: {licence: MIT, source: s, revision: r}}\n"


def _pins(tmp_path, scene_commit=None, robot_commit=FULL):
    (tmp_path / "robots" / "rb").mkdir(parents=True)
    (tmp_path / "robots" / "rb" / "robot.yaml").write_text(
        f"name: rb\nrepository: r\ncommit: {robot_commit}\nconfiguration: rb\nexpansion_sha256: x\nrobot_file: r.xml\nbuild: [g]\n" + LICENCES)
    scene = tmp_path / "scene.yaml"
    own = f"repository: r\ncommit: {scene_commit}\n" if scene_commit else ""
    scene.write_text(f"name: sc\nrobot: rb\n{own}model_sha256: y\nmujoco_version: 4.0.1\n"
                     "scene_file: s.xml\nbuild: [c]\n" + LICENCES)
    return scene


def test_a_build_of_the_same_pin_on_another_os_is_accepted_and_the_pin_stays_one_hash(tmp_path):
    path = _pins(tmp_path)
    path.write_text(path.read_text() + "same_pin_builds:\n  - {sha256: z, built_on: macOS arm64, differs_by: one float, checked: d}\n")
    scene = m.load_scene(path, robots=tmp_path / "robots")
    assert m.accepted_model_hashes(scene) == {"y": "the pin", "z": "macOS arm64"}
    assert scene["model_sha256"] == "y"   # what scenario files and manifests record


def test_a_build_of_the_same_pin_must_say_where_it_was_built_and_why_it_differs(tmp_path):
    path = _pins(tmp_path)
    path.write_text(path.read_text() + "same_pin_builds:\n  - {sha256: z, built_on: macOS arm64}\n")
    with pytest.raises(ValueError, match="differs_by"):
        m.load_scene(path, robots=tmp_path / "robots")


def test_scene_pin_needs_a_full_commit(tmp_path):
    with pytest.raises(ValueError, match="40-character"):
        m.load_scene(_pins(tmp_path, robot_commit="afd32f8"), robots=tmp_path / "robots")


def test_the_scene_is_built_from_its_robot_pin_and_has_no_pin_of_its_own(tmp_path):
    scene = m.load_scene(_pins(tmp_path), robots=tmp_path / "robots")
    assert (scene["name"], scene["robot"], scene["robot_file"], scene["scene_file"]) == ("sc", "rb", "r.xml", "s.xml")
    assert scene["build"] == ["g", "c"]   # generate the robot, then compose the scene
    other = tmp_path / "other"
    other.mkdir()
    assert scene["commit"] == FULL and scene["repository"] == "r"   # the robot's
    with pytest.raises(ValueError, match="belong to the robot pin"):
        m.load_scene(_pins(other, scene_commit=FULL), robots=other / "robots")


def test_the_default_scene_keeps_every_key_of_the_former_single_pin():
    scene = m.load_scene()
    assert all(scene[key] for key in m.SCENE_KEYS) and (scene["name"], scene["robot"]) == ("grocery", "bp000")
    assert set(scene["licences"]) == {"openamr-upperbody-sw", "openamr-platform-sw", "openarm_description", "openarm_mujoco", "mujoco"}


def test_versions_and_revisions_are_read_from_the_pinned_repository():
    # Not copied into our config: the MuJoCo version from ub simulation/requirements.txt, the dependency revisions from
    # upstream_pins.yaml, both at the pinned commit; the pinned repository's own revision from the pin and its patches.
    scene = m.load_scene()
    robot = load_yaml(robot_dir("bp000") / "robot.yaml")
    assert "mujoco_version" not in load_yaml(SCENES_DIR / "grocery.yaml")
    assert all("revision" not in entry for entry in robot["licences"].values())
    requirements = pinned_text("simulation/requirements.txt", robot)
    assert f"mujoco=={scene['mujoco_version']}" in requirements.replace(" ", "")
    assert scene["licences"]["mujoco"]["revision"] == scene["mujoco_version"]
    pins = yaml.safe_load(pinned_text(robot["upstream_pins_file"], robot))["pins"]
    assert scene["licences"]["openarm_description"]["revision"] == pins["openarm_description"]
    assert scene["licences"]["openamr-upperbody-sw"]["revision"].startswith(robot["commit"] + " with " + robot["patches"][0]["commit"])
    sim_pins = yaml.safe_load(pinned_text(robot["sim_pins_file"], robot))
    assert scene["licences"]["openarm_mujoco"]["revision"] == sim_pins["openarm_mujoco"]["commit"]


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def _commit(repo, files, message):
    for name, text in files.items():
        (repo / name).write_text(text)
    _git(repo, "add", *files)
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def test_a_file_a_patch_changes_is_read_as_the_patched_tree_has_it(tmp_path):
    _git(tmp_path, "init", "-q")
    base = _commit(tmp_path, {"a.yaml": "a: 1\n", "b.yaml": "b: 1\n"}, "base")
    pinned = _commit(tmp_path, {"b.yaml": "b: 2\n"}, "pinned")              # the pin's commit
    adds = _commit(tmp_path, {"new.yaml": "n: 1\n"}, "adds a file")         # made on `pinned`
    changes = _commit(tmp_path, {"a.yaml": "a: 3\n"}, "changes a file")    # made on `adds`, same a.yaml as `pinned`
    _git(tmp_path, "checkout", "-q", base)
    elsewhere = _commit(tmp_path, {"b.yaml": "b: 9\n"}, "made on another b.yaml")
    pin = {"commit": pinned, "patches": [{"commit": adds}, {"commit": changes}]}
    assert pinned_text("b.yaml", pin, tmp_path) == "b: 2\n"                 # no patch changes it
    assert pinned_text("new.yaml", pin, tmp_path) == "n: 1\n"               # added by a patch
    assert pinned_text("a.yaml", pin, tmp_path) == "a: 3\n"                 # changed by a patch
    with pytest.raises(ValueError, match="another version"):
        pinned_text("b.yaml", {"commit": pinned, "patches": [{"commit": elsewhere}]}, tmp_path)
    with pytest.raises(RobotModelMissing):
        pinned_text("missing.yaml", pin, tmp_path)


def test_a_task_names_its_scene_and_has_its_own_gate(tmp_path):
    task = load_task(PICK_LIFT)
    assert task.scene == "grocery"
    assert load_gate(PICK_LIFT).min_success_rate == 0.80
    source = (TASKS_DIR / PICK_LIFT / "task.yaml").read_text()
    for name, scene, ok in (("own-scene", "scene: my_scene.yaml", True), ("no-scene", "scene: nowhere", False)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "task.yaml").write_text(source.replace(f"name: {PICK_LIFT}", f"name: {name}").replace("scene: grocery", scene))
        (folder / "my_scene.yaml").write_text((SCENES_DIR / "grocery.yaml").read_text().replace("name: grocery", "name: mine"))
        if ok:
            assert load_task(name, tmp_path).scene == str((folder / "my_scene.yaml").resolve())
        else:
            with pytest.raises(ValueError, match="scene 'nowhere' not found"):
                load_task(name, tmp_path)
    with pytest.raises(ValueError, match="has no gate"):
        load_gate("own-scene", tmp_path)


def test_manifest_has_everything_needed_to_reproduce_a_run():
    scene, layout, cameras, task = m.load_scene(), load_joint_layout(), load_camera_map(), load_task(PICK_LIFT)
    used = ScenarioSet(task.name, s.VAL, 1, {}, tuple(sample_scenarios(s.VAL, 2)))
    manifest = m.build_manifest(scene, layout, cameras, task, scenario_sets=[used], backend_info={"nq": 50})
    assert set(m.REQUIRED) <= set(manifest)
    assert manifest["scene"]["build"] == scene["build"] and manifest["scene"]["robot_file"] == scene["robot_file"]
    assert all(entry["licence"] and entry["source"] and entry["revision"] for entry in manifest["licences"].values())
    right_gripper = manifest["joint_layout"]["joints"][-1]
    assert right_gripper == {"name": "openarm_right_finger_joint1", "sim_joint": "openarm_right_finger_joint1",
                             "sim_actuator": "openarm_right_finger_joint1_position", "sign": 1,
                             "lower": pytest.approx(-0.7854, abs=1e-4), "upper": 0.0, "unit": "rad"}
    assert manifest["conventions"]["quaternion_order"] == "wxyz" and manifest["conventions"]["camera_frame"] == "ros"
    assert manifest["scenarios"] == [{"name": f"{task.name}-val-v1", "split": "val", "count": 2, "sha256": used.sha256,
                                     "scene": "not recorded"}]
    assert manifest["backend_info"] == {"nq": 50}
    assert manifest["embodied_ai_commit"]
    assert "never physical" in manifest["evidence"]
    assert manifest["data_origin"] == "simulation"   # what the exporter and C10 read, not prose
    described = m.build_manifest(scene, layout, cameras, task, backend_info={
        "stand_in": True, "stand_in_reason": "temporary", "camera_extrinsics": {"head_camera": {"parent_body": "neck"}}})
    assert "backend: temporary" in described["stand_ins"]
    with pytest.raises(ValueError, match="must be a bool"):
        m.build_manifest(scene, layout, cameras, task, backend_info={"stand_in": "temporary"})
    head = next(c for c in described["cameras"] if c["key"] == "observation.images.head_camera")
    assert head["extrinsics"] == {"parent_body": "neck"} and head["calibration_source"] == "sim-model"
    assert head["intrinsics"] == pytest.approx({"fx": 579.41, "fy": 579.41, "cx": 320, "cy": 240}, abs=0.01)
    lenient = replace(task, collisions=replace(task.collisions, allowed=(("*", "*"),)))
    assert m.build_manifest(scene, layout, cameras, lenient)["task"] != manifest["task"]
    assert any(x.startswith("task:") and "start region is estimated" in x for x in manifest["stand_ins"])
