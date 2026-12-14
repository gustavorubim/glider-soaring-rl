"""The matched probes must retain the original weather and launch."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from feasibility_flights import modify
from overnight.audit import fingerprint

from soaring_rl.envs.night_scenarios import NIGHT_LEVELS
from soaring_rl.envs.soaring_env import SoaringEnv


@pytest.mark.parametrize("variant", ["short", "wide", "short_wide"])
def test_paired_launch(variant):
    e = SoaringEnv(task_sampler=NIGHT_LEVELS["ordinary"], sky_profile="shifted")
    try:
        e.reset(seed=216110000)
        old = e.task.total_distance
        radius = e.thermals._thermal_radius.copy()
        location = e.thermals._thermal_x.copy()
        cues = e.cues.s.copy()
        pose = e.state.x, e.state.y, e.state.alt
        modify(e, dict(variant=variant, km=old / 1000, fingerprint=fingerprint(e)))
        e.reset(seed=216110000)
        assert e.task.total_distance == pytest.approx(old * (0.6 if "short" in variant else 1))
        np.testing.assert_allclose(
            e.thermals._thermal_radius, radius * (1.5 if "wide" in variant else 1)
        )
        np.testing.assert_array_equal(location, e.thermals._thermal_x)
        np.testing.assert_array_equal(cues, e.cues.s)
        assert (e.state.x, e.state.y, e.state.alt) == pose
    finally:
        e.close()


def test_ideal_map_changes_only_information():
    from feasibility_cues import idealize

    e = SoaringEnv(task_sampler=NIGHT_LEVELS["ordinary"], sky_profile="shifted")
    try:
        e.reset(seed=216110001)
        before = fingerprint(e)
        old = e.cues
        rng = repr(e._sensor_rng.bit_generator.state)
        idealize(e)
        assert fingerprint(e) != before
        assert rng == repr(e._sensor_rng.bit_generator.state)
        np.testing.assert_array_equal(e.cues.x, e.thermals._thermal_x)
        np.testing.assert_array_equal(e.cues.y, e.thermals._thermal_y)
        np.testing.assert_array_equal(e.cues.s, e._mean_strength)
        e.cues = old
        assert fingerprint(e) == before
    finally:
        e.close()
