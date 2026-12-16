"""The C9 writer: C9 names and degrees by joint name, C9 camera keys, and a LeRobot round trip with sidecars that match the C9 schema.

The round trip needs LeRobot (extra `lerobot`, Python >= 3.12) and the C9 schema (openamrobot-interfaces, OA_INTERFACES_ROOT); it
skips without them."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from oa_embodied_ai.gym import c9_writer as c9
from oa_embodied_ai.gym.fake import FakeBackend
from oa_embodied_ai.gym.scenarios import sample_scenarios
from oa_embodied_ai.gym.spec import load_camera_map, load_joint_layout


def test_vector_is_in_c9_order_and_degrees_matched_by_name():
    layout = load_joint_layout()
    radians = np.linspace(-1.0, 1.0, layout.dim)
    out = c9.c9_vector(radians, layout)
    by_name = dict(zip(layout.names, radians))
    assert out.dtype == np.float32
    assert [name for _, name in c9.C9_JOINTS][:2] == ["left_joint_1.pos", "left_joint_2.pos"]
    for (robot, _), value in zip(c9.C9_JOINTS, out):
        assert value == pytest.approx(math.degrees(by_name[robot]), abs=1e-4)
    # the same joints in another order give the same C9 vector: matched by name, never by index
    shuffled = replace(layout, joints=tuple(reversed(layout.joints)))
    assert np.array_equal(c9.c9_vector(radians[::-1], shuffled), out)


def test_vector_refuses_a_layout_without_c9_joints():
    layout = load_joint_layout()
    with pytest.raises(ValueError, match="missing"):
        c9.c9_vector(np.zeros(layout.dim - 1), replace(layout, joints=layout.joints[:-1]))


def test_camera_keys_follow_the_contract_order():
    keys = c9.c9_image_keys(load_camera_map())
    assert list(keys) == ["observation.images.camera_wrist_left", "observation.images.camera_wrist_right",
                          "observation.images.head", "observation.images.base"]
    assert keys["observation.images.head"] == "observation.images.head_camera"


def _schema():
    try:
        return c9.load_c9_schema()
    except FileNotFoundError as error:
        pytest.skip(f"C9 schema not available: {error}")


def test_round_trip_through_lerobot(tmp_path):
    pytest.importorskip("lerobot", reason="LeRobot is the optional extra `lerobot` (Python >= 3.12)")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    schema = _schema()
    backend = FakeBackend(image_size=(64, 64))   # AV1 encoding needs more than the fake's default 8 x 8
    root = tmp_path / "ds"
    writer = c9.C9Writer(root, layout=backend.layout, cameras=backend.cameras, instruction="Pick up the product.",
                         dataset_id="openamrobot/test", dataset_revision="test", backend=backend.describe(),
                         software=[{"name": "test", "version": "0", "commit": None, "repository": "test"}], schema=schema,
                         robot_configuration=b"<mujoco model='test'/>", release_pin=c9.LEROBOT_RELEASE_PIN)
    scenario = sample_scenarios("train", 1)[0]
    states = []

    def described(k):   # what a backend's describe() gives per frame: camera poses in the root body, the root in the world
        pose = {"position": [0.1 * k, 0.0, 1.0], "quaternion": [1.0, 0.0, 0.0, 0.0]}
        return {"camera_extrinsics": {c.key: dict(pose, parent_body="base") for c in backend.cameras.cameras},
                "root_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]}

    for accept in (True, False):
        observation = backend.reset(scenario)
        for k in range(5):
            action = backend.layout.clip(np.asarray(observation.state) + 0.01 * k)
            writer.on_step(observation, action, described(k))
            if accept:
                states.append(c9.c9_vector(observation.state, backend.layout))
            observation = backend.step(action)
        writer.end_episode(c9.EpisodeEvidence(f"ep-{accept}", "success" if accept else "failure",
                                              "test" if accept else "dropped the product", {"scenario": scenario.id}), accept=accept)
    writer.finalize()

    dataset = LeRobotDataset("openamrobot/test", root=root)
    assert (dataset.num_episodes, dataset.num_frames) == (1, 5)
    assert dataset.meta.features["observation.state"]["names"] == [name for _, name in c9.C9_JOINTS]
    assert np.allclose(np.stack([dataset[i]["observation.state"].numpy() for i in range(5)]), np.stack(states), atol=1e-5)
    sidecar = json.loads((root / c9.SIDECAR_DIR / "episode-000000.json").read_text())
    assert c9.sidecar_problems(sidecar, schema) == []
    assert sidecar["native_lerobot"]["length"] == 5 and sidecar["openamrobot"]["provenance"]["data_origin"] == "synthetic"
    # the features carry the profile C11 loads (PR #5); the provenance keeps where the data comes from
    assert {sidecar["native_lerobot"]["features"][k]["profile"] for k in ("observation.state", "action")} == {c9.FEATURE_PROFILE}
    assert sidecar["openamrobot"]["provenance"]["source_profile"] == c9.SOURCE_PROFILE != c9.FEATURE_PROFILE
    rejected = json.loads((root / c9.REJECTED_FILE).read_text())
    assert rejected["accepted"] == 1 and [r["reason"] for r in rejected["rejected"]] == ["dropped the product"]
    assert not (root / c9.SIDECAR_DIR / "episode-000001.json").exists()
    _check_artifacts_identity_and_pin(root, sidecar)
    _check_c10_policy(root, backend.layout, actions=[np.asarray(dataset[i]["action"].numpy()) for i in range(5)])
    _check_calibration_inputs(root, sidecar)


def _check_calibration_inputs(root, sidecar):
    """What a later calibration needs: per-frame poses for the accepted episode only, and each camera's mounting and distortion
    in the bytes its calibration version hashes."""
    import pyarrow.parquet as pq

    table = pq.read_table(root / c9.POSES_DIR / "episode-000000.parquet").to_pydict()
    assert table["frame_index"] == list(range(5))
    assert table["timestamp_ns"] == [s["authoritative_timestamp_ns"] for s in sidecar["openamrobot"]["samples"]]
    assert [p[0] for p in table["camera.head"]] == pytest.approx([0.0, 0.1, 0.2, 0.3, 0.4])
    assert table["root_pose"][0] == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    objects = {k for k in table if k.startswith("object.")}
    assert {"object.eef_pose_left", "object.eef_pose_right"} < objects and len(objects) == 3   # plus the fake's product
    assert all(len(v) == 7 for k, column in table.items() if k not in ("frame_index", "timestamp_ns") for v in column)
    assert not (root / c9.POSES_DIR / "episode-000001.parquet").exists()
    assert json.loads((root / c9.POSES_FORMAT_FILE).read_text()) == c9.POSES_FORMAT
    artifacts = {a["stream"]: a for a in json.loads((root / c9.ARTIFACTS_FILE).read_text()) if a["kind"] == "calibration"}
    config = json.loads((root / artifacts["head"]["path"]).read_text())
    assert config["distortion"].startswith("none")
    assert config["mounting"]["status"] == "not_reported"   # the fake backend's describe() has no camera_extrinsics


def _check_artifacts_identity_and_pin(root, sidecar):
    """Every hash the sidecar declares has its exact bytes in the dataset; info.json names the dataset; the release pin is set."""
    import hashlib

    artifacts = json.loads((root / c9.ARTIFACTS_FILE).read_text())

    def digest(entry):
        return "sha256:" + hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest()

    assert all(digest(a) == a["sha256"] for a in artifacts)
    provenance, streams = sidecar["openamrobot"]["provenance"], sidecar["openamrobot"]["streams"]
    declared = {(None, "robot_configuration"): provenance["robot_configuration_hash"]}
    declared.update({(name, "stream_configuration"): s["configuration_hash"] for name, s in streams.items()})
    declared.update({(name, "calibration"): s["calibration"]["version"] for name, s in streams.items() if "calibration" in s})
    found = {(a.get("stream"), a["kind"]): a["sha256"] for a in artifacts if a["kind"] != "source_profile"}
    assert found == declared
    calibration = {a["stream"]: (a["id"], a["version"]) for a in artifacts if a["kind"] == "calibration"}
    assert calibration == {n: (s["calibration"]["id"], s["calibration"]["version"]) for n, s in streams.items() if "calibration" in s}
    info = json.loads((root / "meta" / "info.json").read_text())
    assert (info["dataset_id"], info["dataset_revision"]) == ("openamrobot/test", "test")
    assert provenance["lerobot_compatibility"]["validated_release_pin"] == c9.LEROBOT_RELEASE_PIN


def _check_c10_policy(root, layout, actions):
    """The policy built from the dataset: its artifacts, identity, release, video limit and action bounds."""
    from dataclasses import asdict

    from oa_embodied_ai.gym import c10_policy as c10

    manifest = {"task": {"name": "grocery-pick-lift"}, "action_rate_hz": layout.rate_hz,
                "joint_layout": {"profile": layout.profile, "joints": [dict(asdict(j), unit="rad") for j in layout.joints]}}
    (root / c10.MANIFEST_FILE).write_text(json.dumps(manifest))
    policy = c10.build_policy(root)
    assert policy["approved"] is True and "values not reviewed" in policy["evidence"]
    assert policy["native_identity"]["episode_ids"] == {"0": "ep-True"}
    assert policy["release"] == {"pin": c9.LEROBOT_RELEASE_PIN, "version": "0.6.1", "commit": c9.LEROBOT_RELEASE_PIN["commit"]}
    assert {c for c in policy["video_content"]} == {c9_key for c9_key, _, _ in c9.C9_CAMERAS}
    assert all(v["max_identical_run"] == c10.max_identical_run(1.0, layout.rate_hz) for v in policy["video_content"].values())
    assert {a["kind"] for a in policy["artifacts"]} == set(c10.POLICY_ARTIFACT_KINDS)
    assert policy["source_profile"]["id"] == c9.SOURCE_PROFILE
    assert {p["profile"] for p in policy["profiles"].values()} == {c9.FEATURE_PROFILE}
    assert set(policy["calibration"]) == {c9_key for c9_key, _, _ in c9.C9_CAMERAS}
    assert all(a == dict({k: c9.DUMMY_CALIBRATION_RESIDUAL[k] for k in ("unit", "name", "statistic", "method")}, max_value=0.0)
               for a in policy["calibration"].values())
    bounds = policy["action_bounds"]
    names = [d["name"] for d in c9.feature_dimensions()["action"]]
    for action in actions:
        assert all(bounds[n]["min"] <= v <= bounds[n]["max"] for n, v in zip(names, action))
    chosen = c10.build_policy(root, chosen={"max_still_s": 2.5}, reason="test: operator pauses", by="test")
    assert chosen["video_content"]["head"]["max_identical_run"] == 76
    assert "max_still_s = 2.5 (by test: test: operator pauses)" in chosen["evidence"] and chosen["id"] != policy["id"]


def test_dummy_calibration_residual_is_c9_valid_labelled_and_accepted_by_the_policy_values():
    """The dummy run's placeholder residual: C9-valid, labelled a placeholder in the only strings C9 allows, and the one residual
    the C10 values accept (#5 `dataset_qa/episode.py`: equal unit, name, statistic, method; value <= max_value)."""
    import jsonschema

    from oa_embodied_ai.gym import c10_policy as c10

    schema = _schema()
    residual = jsonschema.Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/residual"})
    assert list(residual.iter_errors(c9.DUMMY_CALIBRATION_RESIDUAL)) == []
    assert list(residual.iter_errors(c9.NOT_MEASURED_RESIDUAL)) == []
    dummy = c9.DUMMY_CALIBRATION_RESIDUAL
    assert "dummy" in dummy["name"] and "not a measurement" in dummy["method"]
    values = c10.resolve_values(c10.DEFAULT_SOURCE, "grocery-pick-lift")
    assert values["calibration"]["owner"] == "AG03" and dummy["value"] <= values["calibration"]["value"]["max_value"]


def test_c10_values_follow_their_rules():
    from oa_embodied_ai.gym import c10_policy as c10

    assert 29.999999 < c10.min_fps(30) < 30 and c10.min_fps(30) == 1e9 / 33_333_334
    assert c10.max_identical_run(1.0, 30) == 31 and c10.max_identical_run(1.0, 15) == 16
    values = c10.resolve_values(c10.DEFAULT_SOURCE, "grocery-pick-lift")
    assert values["max_still_s"]["value"] == 1.0 and values["max_still_s"]["from"].startswith("default")
    assert values["max_skew_ns"]["owner"] == "AG00"
    with pytest.raises(ValueError, match="give the reason"):
        c10.resolve_values(c10.DEFAULT_SOURCE, "grocery-pick-lift", {"max_still_s": 2.0})
    with pytest.raises(ValueError, match="unknown value"):
        c10.resolve_values(c10.DEFAULT_SOURCE, "grocery-pick-lift", {"lift_height_m": 0.1}, reason="no")
    assert c10.chosen_values(["max_still_s=2.5", 'stream_quality={"max_reuse": 1}']) == {"max_still_s": 2.5,
                                                                                         "stream_quality": {"max_reuse": 1}}


def test_action_bounds_hold_a_clipped_action_at_every_limit():
    """float32 rounding of a clipped action at a limit stays inside the bound, because the bound is converted the same way."""
    from oa_embodied_ai.gym import c10_policy as c10

    layout = load_joint_layout()
    bounds = c10.action_bounds(layout)
    names = [d["name"] for d in c9.feature_dimensions()["action"]]
    for edge in ([j.lower for j in layout.joints], [j.upper for j in layout.joints]):
        values = c9.c9_vector(layout.clip(np.asarray(edge) * (1 + 1e-9)), layout)
        assert all(bounds[n]["min"] <= float(v) <= bounds[n]["max"] for n, v in zip(names, values))

