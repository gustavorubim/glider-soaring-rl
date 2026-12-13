import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.group_curriculum import FAMILIES, GroupCurriculum  # noqa: E402


def test_group_selection_uses_only_audited_training_outcomes_and_keeps_coverage():
    sampler = GroupCurriculum("failure")
    sampler.started[:] = 3
    before = sampler.probabilities()
    for _ in range(30):
        sampler.record("easy", dict(outcome="finished", safe=1))
        sampler.record("sparse", dict(outcome="landed_out", safe=0))
    after = sampler.probabilities()
    assert after[FAMILIES.index("sparse")] > before[FAMILIES.index("sparse")]
    assert after[FAMILIES.index("easy")] < before[FAMILIES.index("easy")]
    assert np.all(after >= 0.5 / len(FAMILIES)) and np.isclose(after.sum(), 1.0)


def test_uniform_control_visits_every_group_twice_and_remains_uniform():
    sampler = GroupCurriculum("uniform")
    rng = np.random.default_rng(41)
    draws = [sampler(rng)["training_family"] for _ in range(2 * len(FAMILIES))]
    assert all(draws.count(k) == 2 for k in FAMILIES)
    np.testing.assert_allclose(sampler.probabilities(), np.full(len(FAMILIES), 1 / len(FAMILIES)))
