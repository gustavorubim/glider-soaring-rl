"""Deterministic artificial scans and receipt timestamps only."""

import numpy as np
import pytest
import world_dec23_cloudcal_model as cal
import world_dec23_cloudcast_model as cast

DAY = "20000229"


def frames():
    ts = cast.timing(DAY)
    cloud = np.random.default_rng(43).integers(0, 2, size=(16, 61, 61)).astype(float)
    return dict(
        stamps=ts,
        receipt=ts + 100,
        cloud=cloud,
        u=np.zeros_like(cloud),
        v=np.zeros_like(cloud),
        wind_receipt=np.full_like(cloud, ts[0]),
    )


def replay(a):
    ref = cast.chart(DAY, a)
    return ref, cal.chart(DAY, a, ref)


def test_bins_shrink_and_clip():
    boundary = np.array([0.2, 0.4, 0.6, 0.8])
    assert cal._bins(np.r_[0.0, boundary, 1.0]).tolist() == [0, 1, 2, 3, 4, 4]
    assert cal._bins(np.nextafter(boundary, 0.0)).tolist() == [0, 1, 2, 3]
    prev = np.array([0.0, 0.2, 0.4, 0.8, 1.0])
    current = np.array([0.0, 0.39, 0.41, 0.6, 0.99])
    y = np.array([0.0, 1.0, np.nan, 0.0, 0.0])
    binned, pooled = cal._correct(prev, current, y)
    np.testing.assert_allclose(binned, current + [0.0, 0.8 / 21, 0.0, 0.0, -1.8 / 22])
    np.testing.assert_allclose(pooled, np.maximum(current - 1 / 24, 0.0))
    prev = np.array([0.1, 0.9])
    current = np.array([0.0, 1.0])
    assert np.array_equal(cal._correct(prev, current, current)[0], current)


def test_chart_and_independent_displacement():
    a = frames()
    ref, out = replay(a)
    assert cal.NAMES == ("calibrated", "raw", "global", "displaced")
    for mode in cal.MODES:
        assert out[mode].shape == (14, 4, 31, 31)
        assert out[mode].dtype == np.float64
        assert np.array_equal(out[mode][:, 1], ref[mode][:, 0])
        assert np.array_equal(out[mode + "_support"], ref[mode + "_support"])
        assert (out[mode][0, :3] == ref[mode][0, 0]).all()
    assert out["standard_update"].tolist() == [False] + [True] * 13
    assert (out["standard_valid"] == 961).all()
    assert not out["missed_update"].any() and not out["missed_valid"].any()
    assert (out["missed"][:, :3] == ref["missed"][:, 0:1]).all()
    assert np.array_equal(out["missed"][:, 3], ref["missed"][:, 5])
    assert np.array_equal(out["standard_last"], a["cloud"][1:15, 15:46, 15:46])
    assert np.array_equal(out["missed_last"], a["cloud"][:14, 15:46, 15:46])
    # Verify a later correction from the immediately preceding uncorrected
    # forecast with separate displaced errors and the same verifying pixels.
    k = 5
    y = a["cloud"][k + 1, 15:46, 15:46]
    for raw, corrected in [(0, 0), (5, 3)]:
        prev, current = ref["standard"][k - 1 : k + 1, raw]
        pred = current.copy()
        for b in range(5):
            lo, hi = b / 5, (b + 1) / 5 if b < 4 else 1.1
            past = (lo <= prev) & (prev < hi)
            pred[(lo <= current) & (current < hi)] += (y - prev)[past].sum() / (past.sum() + 20)
        np.testing.assert_allclose(out["standard"][k, corrected], np.clip(pred, 0, 1))
        if raw == 0:
            pooled = (y - prev).sum() / (y.size + 20)
            np.testing.assert_allclose(out["standard"][k, 2], np.clip(current + pooled, 0, 1))


def test_receipt_boundary_and_missed_older_observation():
    a = frames()
    a["receipt"][2] = a["stamps"][2] + 360
    a["receipt"][3] = a["stamps"][3] + 360.1
    a["cloud"][2, 15, 15] = np.nan
    ref, out = replay(a)
    assert out["standard_update"][1] and not out["standard_update"][2]
    assert out["standard_valid"][1:3].tolist() == [960, 0]
    assert out["standard_last"][2, 0, 0] == -1
    assert np.array_equal(out["standard_last"][2], out["standard_last"][1])
    assert (out["standard"][2, :3] == ref["standard"][2, 0]).all()
    assert np.array_equal(out["standard"][2, 3], ref["standard"][2, 5])


def test_half_quality_rule_and_missing_never_clear():
    a = frames()
    for i, count in [(2, 480), (3, 481)]:
        z = np.full(961, np.nan)
        z[:count] = 1.0
        a["cloud"][i, 15:46, 15:46] = z.reshape(31, 31)
    ref, out = replay(a)
    assert out["standard_valid"][1:3].tolist() == [480, 481]
    assert out["standard_update"][1:3].tolist() == [False, True]
    assert np.sum(out["standard_last"][2] == -1) == 480
    assert (out["standard"][1, :3] == ref["standard"][1, 0]).all()
    q = ref["standard"][1, 0].ravel()[:481]
    expected = ref["standard"][2, 0] + (1 - q).sum() / 501
    np.testing.assert_allclose(out["standard"][2, 2], np.minimum(1.0, expected))


def test_no_support_no_correction():
    a = frames()
    a["receipt"] += 4000
    _, out = replay(a)
    for mode in cal.MODES:
        assert (out[mode] == 0.5).all()
        assert not out[mode + "_update"].any()
        assert (out[mode + "_last"] == -1).all()


def test_future_invariance_and_complete_reference_check():
    a = frames()
    ref, before = replay(a)
    a["cloud"][5:] = 1.0 - a["cloud"][5:]
    a["u"][5:] = 15.0
    changed, after = replay(a)
    for key in before:
        assert np.array_equal(before[key][:4], after[key][:4])
    assert not np.array_equal(before["standard"][4], after["standard"][4])
    with pytest.raises(ValueError):
        cal.chart(DAY, a, ref)
    changed["missed_support"][0, 0] += 1.0
    with pytest.raises(ValueError):
        cal.chart(DAY, a, changed)


def test_invalid_time_and_nonbinary():
    a = frames()
    a["stamps"][2] -= 121
    with pytest.raises(ValueError):
        cal.chart(DAY, a, {})
    a = frames()
    a["cloud"][1, 15, 15] = 0.5
    with pytest.raises(ValueError):
        replay(a)
