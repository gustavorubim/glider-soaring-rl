import sys
from pathlib import Path

import numpy as np

from soaring_rl.envs import EgocentricObservationWrapper, SoaringEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from overnight.cloud_visibility import CloudVisibility  # noqa: E402
from overnight.instrument_ablation import mask_stack  # noqa: E402


def test_masks_change_only_named_channels_in_each_frame():
    obs = np.arange(1, 569, dtype=np.float32).reshape(2, 284)
    orig = obs.copy()
    masks = {
        "clouds": list(range(14, 63)),
        "wind": [12, 13],
        "memory": list(range(63, 71)),
        "varios": [5, 6, *range(63, 71)],
    }
    for kind, channels in masks.items():
        result = mask_stack(obs, kind).reshape(2, 4, 71)
        expected = orig.copy().reshape(2, 4, 71)
        expected[:, :, channels] = 0
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(obs, orig)


def test_no_cues_changes_only_the_raster_for_an_identical_flight():
    def make(probability):
        env = SoaringEnv(task_distance_km=5, wind_speed=2, sky_profile="changing")
        return CloudVisibility(
            EgocentricObservationWrapper(env, wind=True, cloud_map=True), probability
        )

    normal, blue = make(0), make(1)
    a, _ = normal.reset(seed=8101)
    b, _ = blue.reset(seed=8101)
    assert normal.unwrapped.cues.s.size and not normal.cloudless and blue.cloudless
    np.testing.assert_array_equal(normal.unwrapped.cues.s, blue.unwrapped.cues.s)
    for _ in range(12):
        np.testing.assert_array_equal(a[:14], b[:14])
        assert np.all(b[14:63] == 0)
        act = np.array((0.25, -0.1))
        a, ra, _, _, _ = normal.step(act)
        b, rb, _, _, _ = blue.step(act)
        assert ra == rb and normal.unwrapped.state.alt == blue.unwrapped.state.alt
