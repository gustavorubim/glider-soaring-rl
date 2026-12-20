"""Synthetic receipts, maps and clocks only."""

import numpy as np
import pytest
import world_dec23_cloudcal_model as cal
import world_dec23_cloudcast_model as cast
import world_dec23_cloudlag_model as lag

DAY = "20000229"


def frames():
    ts = cast.timing(DAY)
    image = np.random.default_rng(37).integers(0, 2, size=(16, 61, 61)).astype(float)
    return dict(
        stamps=ts,
        receipt=ts + 150,
        cloud=image,
        wind_receipt=np.full_like(image, ts[0]),
        u=np.full_like(image, 1.25),
        v=np.full_like(image, -0.8),
    )


def run(a):
    return lag.chart(DAY, a, cast.chart(DAY, a))


def test_preserves_baseline_and_matches_raw_missed_forecast():
    a = frames()
    ref = cast.chart(DAY, a)
    original = cal.chart(DAY, a, ref)
    result = lag.chart(DAY, a, ref)
    assert set(result) == set(original)
    for name, values in original.items():
        assert result[name].dtype == values.dtype
        if name not in {"missed", "missed_valid", "missed_update"}:
            assert np.array_equal(result[name], values)
    assert result["missed_update"].tolist() == [False, False] + [True] * 12
    assert (result["missed_valid"] == 961).all()
    assert np.array_equal(result["missed"][:2], original["missed"][:2])
    assert np.array_equal(result["missed"][:, 1], original["missed"][:, 1])
    for k in range(2, 14):
        observed = a["cloud"][k, 15:46, 15:46]
        for method, prior in ((0, 1), (3, 3)):
            maps = original["missed"][:, prior]
            expected, pooled = cal._correct(maps[k - 2], maps[k], observed)
            assert np.array_equal(result["missed"][k, method], expected)
            if method == 0:
                assert np.array_equal(result["missed"][k, 2], pooled)


def test_suppressed_and_future_frames_cannot_affect_missed_decision():
    a = frames()
    before = run(a)
    # At k=4 scan 5 is withheld. At k=5 scan 5 can verify the earlier map.
    a["cloud"][5:] = 1.0 - a["cloud"][5:]
    a["u"][5:] = 13.0
    a["cloud"][6:, :8] = np.nan
    after = run(a)
    for key in before:
        if key.startswith("missed"):
            assert np.array_equal(before[key][:5], after[key][:5])
    assert not np.array_equal(before["missed"][5], after["missed"][5])


def test_receipt_boundary_and_no_carry_forward():
    a = frames()
    a["receipt"][2] = a["stamps"][3] + 360
    a["receipt"][3] = a["stamps"][4] + 360.01
    a["receipt"][4] = a["stamps"][5] + 180
    ref = cast.chart(DAY, a)
    out = lag.chart(DAY, a, ref)
    assert out["missed_update"][2:5].tolist() == [True, False, True]
    assert out["missed_valid"][3] == 0
    assert (out["missed_last"][3] == -1).all()
    assert (out["missed"][3, :3] == ref["missed"][3, 0]).all()
    assert np.array_equal(out["missed"][3, 3], ref["missed"][3, 5])


def test_partial_labels_and_unknowns():
    a = frames()
    for k, n in [(2, 480), (3, 481)]:
        z = np.full(961, np.nan)
        z[:n] = 1.0
        a["cloud"][k, 15:46, 15:46] = z.reshape(31, 31)
    ref = cast.chart(DAY, a)
    out = lag.chart(DAY, a, ref)
    assert out["missed_valid"][2:4].tolist() == [480, 481]
    assert out["missed_update"][2:4].tolist() == [False, True]
    assert np.count_nonzero(out["missed_last"][3] == -1) == 480
    assert (out["missed"][2, :3] == ref["missed"][2, 0]).all()
    residual = (1 - ref["missed"][1, 0].ravel()[:481]).sum() / 501
    expected = np.clip(ref["missed"][3, 0] + residual, 0, 1)
    np.testing.assert_allclose(out["missed"][3, 2], expected)


def test_no_fresh_observation():
    a = frames()
    a["receipt"] += 4000
    out = run(a)
    assert not out["missed_valid"].any() and not out["missed_update"].any()
    assert (out["missed"] == 0.5).all()


def test_clock_and_reference_checks():
    a = frames()
    ref = cast.chart(DAY, a)
    ref["standard_support"][0, 0] += 1
    with pytest.raises(ValueError):
        lag.chart(DAY, a, ref)
    a["stamps"][4] -= 121.0
    with pytest.raises(ValueError):
        lag.chart(DAY, a, {})
