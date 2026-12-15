"""RC2-AG02: the MuJoCo backend on the OpenAMRobot 2.0 model in the grocery scene. Skipped without MuJoCo or without the built scene.

The robot pin of config/robots/bp000/robot.yaml is not (yet) an entry of upperbody-sw's simulation/expansion_lock.yaml, so the backend
refuses it by default. To run these tests on such a pin, the caller must say so: OA_AG02_ALLOW_UNLOCKED=1, and, if the scene built here
does not hash to the pinned model_sha256, OA_AG02_MODEL_SHA256=<the hash it expects>. Both are recorded in describe().
"""

import os
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from oa_embodied_ai.gym import conformance as c  # noqa: E402
from oa_embodied_ai.gym.backends.mujoco_openamrobot import (ModelNotLocked, MujocoOpenAMRobotBackend, locked_hashes,  # noqa: E402
                                                            model_hash)
from oa_embodied_ai.gym.conformance import check_backend  # noqa: E402
from oa_embodied_ai.gym.interfaces import SimulationError  # noqa: E402
from oa_embodied_ai.gym.manifest import load_scene  # noqa: E402
from oa_embodied_ai.gym.scenarios import sample_scenarios  # noqa: E402
from oa_embodied_ai.gym.spec import PICK_LIFT, load_camera_map, upperbody_checkout  # noqa: E402
from oa_embodied_ai.gym.splits import TRAIN, VAL  # noqa: E402
from oa_embodied_ai.gym.task import load_task  # noqa: E402

SCENE = load_scene()
if not (upperbody_checkout() / SCENE["scene_file"]).is_file():
    pytest.skip(f"scene not built: {upperbody_checkout() / SCENE['scene_file']}", allow_module_level=True)

ALLOW_UNLOCKED = os.environ.get("OA_AG02_ALLOW_UNLOCKED") == "1"
EXPECTED_MODEL = os.environ.get("OA_AG02_MODEL_SHA256") or None
TASK = load_task(PICK_LIFT)


def small_cameras():
    cameras = load_camera_map()
    return replace(cameras, cameras=tuple(replace(cam, width=64, height=48) for cam in cameras.cameras))


def make(**kwargs):
    options = dict(cameras=small_cameras(), allow_unlocked=ALLOW_UNLOCKED, expected_model_sha256=EXPECTED_MODEL)
    options.update(kwargs)
    return MujocoOpenAMRobotBackend(**options)


@pytest.fixture(autouse=True)
def _mujoco_log_elsewhere(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # MuJoCo writes MUJOCO_LOG.TXT to the working directory


def test_conforms_on_grocery_pick_lift():
    scenarios = sample_scenarios(TRAIN, 1) + sample_scenarios(VAL, 1)
    assert check_backend(make, task=TASK, scenarios=scenarios) == []


def test_two_fresh_backends_give_the_same_episode():
    scenario = sample_scenarios(TRAIN, 1)[0]
    assert c._check_determinism(make, scenario, 10) == []
    first, second = make(), make()
    a, b = first.reset(scenario), second.reset(scenario)
    target = first.layout.clip(a.state)
    target[first.layout.names.index("openarm_right_joint2")] += 0.2
    for _ in range(15):
        a, b = first.step(target), second.step(target)
    assert np.array_equal(a.state, b.state)
    assert all(np.array_equal(a.images[k], b.images[k]) for k in a.images)
    first.close(), second.close()


def test_the_pinned_model_runs_only_if_it_is_in_the_lock():
    locked = SCENE["expansion_sha256"] in locked_hashes(SCENE)
    if locked:
        MujocoOpenAMRobotBackend(cameras=small_cameras(), expected_model_sha256=EXPECTED_MODEL).close()
    else:
        with pytest.raises(ModelNotLocked, match="refusing to run"):
            MujocoOpenAMRobotBackend(cameras=small_cameras(), expected_model_sha256=EXPECTED_MODEL)
        assert make().describe()["lock"] == "NOT IN LOCK (allowed by the caller)"


def test_a_hash_that_is_not_in_the_lock_is_refused():
    with pytest.raises(ModelNotLocked, match="refusing to run"):
        MujocoOpenAMRobotBackend(cameras=small_cameras(), scene=dict(SCENE, expansion_sha256="0" * 64))


def test_a_robot_file_from_another_expansion_or_an_edited_scene_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not generated from expansion"):
        make(scene=dict(SCENE, expansion_sha256="0" * 64), allow_unlocked=True)
    with pytest.raises(ValueError, match="expected " + "1" * 64):
        make(expected_model_sha256="1" * 64)
    scene = upperbody_checkout() / SCENE["scene_file"]
    robot = scene.parent / SCENE["robot_file"].split("/")[-1]
    (tmp_path / robot.name).write_bytes(robot.read_bytes())
    (tmp_path / scene.name).write_bytes(scene.read_bytes() + b"<!-- a comment changes nothing -->")
    assert model_hash(tmp_path / scene.name, robot.name) == model_hash(scene, robot.name)
    (tmp_path / robot.name).write_text(robot.read_text().replace('gravity="0 0 -9.81"', 'gravity="0 0 -1"'))
    assert model_hash(tmp_path / scene.name, robot.name) != model_hash(scene, robot.name)


def test_refuses_another_mujoco_version(monkeypatch):
    monkeypatch.setattr("mujoco.__version__", "4.1.0")
    with pytest.raises(RuntimeError, match="installs " + SCENE["mujoco_version"]):
        make()


def test_describe_says_what_was_simulated():
    backend = make()
    info = backend.describe()
    assert info["stand_in"] is False
    assert info["expansion_sha256"] == SCENE["expansion_sha256"] and len(info["model_sha256"]) == 64
    assert info["upperbody_sw"]["commit"] == SCENE["commit"]
    assert info["rate_hz"] == 30.0 and info["substeps"] * info["timestep_s"] * 30 == pytest.approx(1.0)
    assert backend.layout.dim == 16
    backend.close()


def test_the_camera_map_matches_the_model():
    backend = make()
    observation = backend.reset(sample_scenarios(TRAIN, 1)[0])
    cameras = backend.cameras
    assert set(observation.images) == {cam.observation_key for cam in cameras.cameras}
    assert all(observation.images[cam.observation_key].shape == cam.shape for cam in cameras.cameras)
    extrinsics = backend.describe()["camera_extrinsics"]
    assert set(extrinsics) == set(cameras.keys)
    root = backend.model.body(backend._root)
    model, data = backend.model, backend.data
    for cam in cameras.cameras:
        e = extrinsics[cam.key]
        assert e["parent_body"] == root.name and np.linalg.norm(e["quaternion"]) == pytest.approx(1.0)
        # the optical +z, put back into the world, is the direction the MuJoCo camera looks (its -z)
        rotation = np.zeros(9)
        backend._mj.mju_quat2Mat(rotation, np.asarray(e["quaternion"]))
        forward = data.xmat[root.id].reshape(3, 3) @ rotation.reshape(3, 3)[:, 2]
        looks = -data.cam_xmat[model.camera(cam.sim_name).id].reshape(3, 3)[:, 2]
        assert forward == pytest.approx(looks, abs=1e-9)
        position = data.xpos[root.id] + data.xmat[root.id].reshape(3, 3) @ np.asarray(e["position"])
        assert position == pytest.approx(data.cam_xpos[model.camera(cam.sim_name).id], abs=1e-9)
    backend.close()


def test_every_joint_responds_on_its_own_and_moves_its_own_hand_and_wrist_image():
    backend = make()
    try:
        assert c._check_response(backend, sample_scenarios(TRAIN, 1)[0]) == []
    finally:
        backend.close()


def test_driving_a_hand_into_the_shelf_reports_a_prohibited_contact():
    backend = make()
    try:
        scenario = sample_scenarios(TRAIN, 1)[0]
        assert TASK.collision_probe, "the scene has no collision probe"
        assert c._check_collision_is_reported(backend, scenario, TASK) == []
        assert any(TASK.collisions.is_prohibited(x) for x in backend.contacts_since_last_step() + backend.contacts())
    finally:
        backend.close()


def test_a_diverged_simulation_raises_and_the_next_reset_recovers():
    backend = make()
    scenario = sample_scenarios(TRAIN, 1)[0]
    hold = backend.layout.clip(backend.reset(scenario).state)
    backend.data.qvel[:] = 1e12
    with pytest.raises(SimulationError):
        backend.step(hold)
    backend.reset(scenario)
    backend.step(hold)
    backend.close()
