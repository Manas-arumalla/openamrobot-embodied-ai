"""The evaluation gate of a task (config/tasks/<name>/gate.yaml), and what a backend must say for a result to count.

The verdict on a set of held-out outcomes (PASS, FAIL or INCOMPLETE) is `oa_embodied_ai.evaluation.gate.judge`: imports go one way,
evaluation -> gym. A missed gate is reported, not hidden.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional

from oa_embodied_ai.gym.spec import PICK_LIFT, TASKS_DIR, load_yaml, task_dir


@dataclass(frozen=True)
class Gate:
    heldout_episodes: int
    min_success_rate: float
    max_prohibited_collisions: int
    max_joint_limit_violations: int
    status: str = "proposed"
    source: str = ""


def load_gate(task: str = PICK_LIFT, directory: pathlib.Path = TASKS_DIR) -> Gate:
    """The pass mark of the task called `task`, from `directory/<task>/gate.yaml`."""
    path = task_dir(task, directory) / "gate.yaml"
    if not path.is_file():
        raise ValueError(f"task {task!r} has no gate: {path} does not exist")
    data = load_yaml(path)
    return Gate(heldout_episodes=int(data["heldout_episodes"]), min_success_rate=float(data["min_success_rate"]),
                max_prohibited_collisions=int(data["max_prohibited_collisions"]),
                max_joint_limit_violations=int(data["max_joint_limit_violations"]),
                status=data.get("status", ""), source=data.get("source", ""))


PROVENANCE_KEYS = ("expansion_sha256", "model_sha256")   # with upperbody_sw.commit: which robot and scene the episodes ran on


def provenance_problems(backend_info: Optional[Mapping[str, Any]]) -> List[str]:
    """What is missing from a backend's describe() to say which robot and scene a result comes from. `check_backend` and the
    verdict (`evaluation.gate.judge`) both use it."""
    info = backend_info or {}
    missing = [key for key in PROVENANCE_KEYS if not info.get(key)]
    if not (info.get("upperbody_sw") or {}).get("commit"):
        missing.append("upperbody_sw.commit")
    return [f"backend facts lack {', '.join(missing)}"] if missing else []
