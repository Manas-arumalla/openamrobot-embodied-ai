"""The scripted expert on the temporary MuJoCo backend, from home. Skipped without MuJoCo or without the built scene."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from oa_embodied_ai.gym.backends.mujoco_ik import MujocoIk  # noqa: E402
from oa_embodied_ai.gym.backends.mujoco_temp import TempMujocoBackend, scene_path  # noqa: E402
from oa_embodied_ai.gym.expert import ScriptedExpert  # noqa: E402
from oa_embodied_ai.gym.rollout import run_episode  # noqa: E402
from oa_embodied_ai.gym.scenarios import sample_scenarios  # noqa: E402
from oa_embodied_ai.gym.spec import PICK_LIFT  # noqa: E402
from oa_embodied_ai.gym.task import evaluate_episode, load_task  # noqa: E402

TASK = load_task(PICK_LIFT)

if not scene_path().is_file():
    pytest.skip(f"scene not built: {scene_path()}", allow_module_level=True)


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(TempMujocoBackend, "_render", lambda self, name, height, width: None)   # the expert needs no images
    backend = TempMujocoBackend()
    yield backend
    backend.close()


@pytest.mark.parametrize("index", [0, 1])
def test_picks_from_home_without_clipping(backend, index):
    expert = ScriptedExpert(backend.layout, MujocoIk(backend))
    episode = run_episode(backend, expert, sample_scenarios("train", 1, start=index)[0], TASK)
    outcome = evaluate_episode(episode.records, backend.layout, TASK)
    assert outcome.success, (outcome.failure, expert.plan_error)
    assert not any(r.clipped for r in episode.records)


def test_fails_on_a_product_out_of_reach(backend):
    scenario = sample_scenarios("train", 1)[0]
    body = TASK.object_body
    far = replace(scenario, objects={body: (1.6,) + tuple(scenario.objects[body][1:])})
    expert = ScriptedExpert(backend.layout, MujocoIk(backend))
    expert.act(backend.reset(far))
    assert "out of reach" in expert.plan_error


def test_ik_leaves_the_simulation_alone(backend):
    backend.reset(sample_scenarios("train", 1)[0])
    before = backend.data.qpos.copy()
    joints, position_error, _ = MujocoIk(backend)(np.array([0.59, 0.16, 0.93]), np.array([1.0, 0, 0, 0]),
                                                  np.array([-0.5, 0, 0, 1.6, 0, -0.5, 0]), backend.layout.lower[:7], backend.layout.upper[:7])
    assert position_error < 1e-4 and np.array_equal(before, backend.data.qpos)
