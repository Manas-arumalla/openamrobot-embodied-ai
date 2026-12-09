"""The verdict on a set of held-out outcomes, against the task's gate (gym/config/tasks/<name>/gate.yaml). A missed gate is reported,
not hidden.

The gate's values and the provenance check are in `oa_embodied_ai.gym.gate` (`check_backend` uses the check too); the judging is here,
because imports go one way: evaluation -> gym.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from statistics import NormalDist
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from oa_embodied_ai.gym.gate import Gate, provenance_problems
from oa_embodied_ai.gym.scenarios import ScenarioSet
from oa_embodied_ai.gym.splits import TEST
from oa_embodied_ai.gym.task import EpisodeOutcome

PASS = "PASS"
FAIL = "FAIL"
INCOMPLETE = "INCOMPLETE"


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson score interval for a success rate (Wilson 1927; recommended by Brown, Cai and DasGupta 2001, Statistical Science 16:101).

    Unlike the normal-approximation interval it stays inside [0, 1] and is not zero-width at 0/n or n/n.
    With no episodes nothing is known, so n = 0 gives (0.0, 1.0).
    """
    if n < 0 or not 0 <= successes <= n:
        raise ValueError(f"need 0 <= successes <= n, got {successes} of {n}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n == 0:
        return 0.0, 1.0
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / n
    scale = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass
class Verdict:
    result: str
    episodes: int
    success_rate: float
    prohibited_collisions: int
    joint_limit_violations: int
    failures: Dict[str, int]
    reasons: List[str] = field(default_factory=list)
    success_interval_95: Tuple[float, float] = (0.0, 1.0)   # Wilson; the gate compares the rate itself, not the interval


def judge(outcomes: Sequence[EpisodeOutcome], gate: Gate, scenario_set: ScenarioSet,
          backend_info: Optional[Mapping[str, Any]] = None) -> Verdict:
    """PASS, FAIL or INCOMPLETE. Every unmet condition is listed in `reasons`.

    A PASS or FAIL needs one outcome for every scenario of a test set that is at least as large as the gate asks for. Anything else is
    INCOMPLETE, so an invalid episode can't be left out and val results can't pass. So is a result whose `backend_info` (the backend's
    describe()) does not say which robot and scene it ran on. An outcome that is repeated or not from the set is a mistake in the
    caller and raises ValueError.
    """
    _check_membership(outcomes, scenario_set)
    count = len(outcomes)
    successes = sum(o.success for o in outcomes)
    rate = successes / count if count else 0.0
    collisions = sum(len(o.prohibited_collisions) for o in outcomes)
    limits = sum(len(o.joint_limit_violations) for o in outcomes)
    failures = dict(Counter(o.failure for o in outcomes if o.failure))

    reasons = []
    if rate < gate.min_success_rate:
        reasons.append(f"success rate {rate:.2%} < {gate.min_success_rate:.0%}")
    if collisions > gate.max_prohibited_collisions:
        reasons.append(f"{collisions} prohibited collisions > {gate.max_prohibited_collisions}")
    if limits > gate.max_joint_limit_violations:
        reasons.append(f"{limits} joint-limit violations > {gate.max_joint_limit_violations}")
    result = FAIL if reasons else PASS
    required = max(gate.heldout_episodes, len(scenario_set.scenarios))
    if count < required:
        reasons.append(f"{count} episodes < {required} required")
        result = INCOMPLETE
    if scenario_set.split != TEST:
        reasons.append(f"{scenario_set.name} is not a test set")
        result = INCOMPLETE
    missing = provenance_problems(backend_info)
    if missing:
        reasons += missing
        result = INCOMPLETE
    return Verdict(result, count, rate, collisions, limits, failures, reasons, wilson_interval(successes, count))


def _check_membership(outcomes: Sequence[EpisodeOutcome], scenario_set: ScenarioSet) -> None:
    known = {s.id: s for s in scenario_set.scenarios}
    seen = set()
    for outcome in outcomes:
        scenario = outcome.scenario
        if scenario is None or known.get(scenario.id) != scenario:
            raise ValueError(f"an outcome is not from {scenario_set.name}: {scenario.id if scenario else 'no scenario'}")
        if scenario.id in seen:
            raise ValueError(f"scenario {scenario.id} is judged twice")
        seen.add(scenario.id)
