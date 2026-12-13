import numpy as np
import pytest

from soaring_rl.envs import EgocentricObservationWrapper, SoaringEnv


@pytest.mark.parametrize("profile", ["reference", "changing"])
def test_altimeter_offset_changes_indicated_clearance_without_changing_the_aircraft(profile):
    def make(b):
        return EgocentricObservationWrapper(
            SoaringEnv(sky_profile=profile, altimeter_bias_m=b, wind_speed=1, task_distance_km=5),
            wind=True,
            cloud_map=True,
        )

    a, b = make(-25), make(25)
    oa, _ = a.reset(seed=4821)
    ob, _ = b.reset(seed=4821)
    for _ in range(30):
        assert ob[4] - oa[4] == pytest.approx(0.05, abs=1e-6)
        np.testing.assert_array_equal(np.delete(oa, 4), np.delete(ob, 4))
        assert a.unwrapped.state.alt == b.unwrapped.state.alt
        act = np.array((0.35, -0.2))
        oa, ra, _, _, _ = a.step(act)
        ob, rb, _, _, _ = b.step(act)
        assert ra == rb


def test_training_altimeter_noise_is_seeded_and_independent_of_weather():
    a = SoaringEnv(sky_profile="changing", task_distance_km=5, altimeter_bias_range_m=25)
    b = SoaringEnv(sky_profile="changing", task_distance_km=5)
    errors = []
    for seed in (4002, 4003, 4002):
        a.reset(seed=seed)
        b.reset(seed=seed)
        assert a.state == b.state and a.max_time == b.max_time
        np.testing.assert_array_equal(a.thermals._thermal_strength, b.thermals._thermal_strength)
        np.testing.assert_array_equal(a.cues.s, b.cues.s)
        errors.append(a.pilot_altitude - b.pilot_altitude)
    assert errors[0] == errors[2] and errors[0] != errors[1]
    assert all(-25 <= x <= 25 for x in errors)
