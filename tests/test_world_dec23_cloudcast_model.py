import numpy as np
import pytest
import world_dec23_cloudcast_model as m


def dummy():
    t = m.timing("20240308")
    a = np.random.default_rng(12).integers(0, 2, (61, 61)).astype(float)
    frames = np.stack([np.roll(a, (i, 2 * i), axis=(0, 1)) for i in range(16)])
    return dict(
        stamps=t,
        receipt=t + 130,
        cloud=frames,
        u=np.full_like(frames, 4000 / 1800),
        v=np.full_like(frames, 2000 / 1800),
        wind_receipt=np.full_like(frames, t[0]),
    )


def test_direction():
    a = dummy()
    assert m.shift(*a["cloud"][:2]) == (1, 2)
    t = a["stamps"]
    d = {k: v[:2] for k, v in a.items()}
    p, s = m.predict(d, t[1] + 360, t[2], False)
    assert s == [360, 1, 1, 1]
    assert np.allclose(p[0], m.smooth(a["cloud"][2])[m.Y, m.X])
    assert np.allclose(p[2], p[3])
    assert not np.allclose(p[0], p[1])
    assert not np.allclose(p[0], p[5])


def test_no_future_or_delayed():
    a = dummy()
    t = a["stamps"]
    x = m.chart("20240308", a)
    a["cloud"][2:] = 0
    a["v"][2:] = -10
    assert np.array_equal(x["standard"][0], m.chart("20240308", a)["standard"][0])
    a["receipt"][1] = t[1] + 400
    assert np.array_equal(x["missed"][0], m.chart("20240308", a)["standard"][0])


def test_expiry_and_missing():
    a = dummy()
    a["receipt"] += 4000
    x = m.chart("20240308", a)
    assert (x["standard"] == 0.5).all()
    a["receipt"][0] = 0
    with pytest.raises(ValueError):
        m.chart("20240308", a)


def test_ties():
    a = np.zeros((61, 61))
    assert m.shift(a, a) == (0, 0)
    assert m.shift(a, a + np.nan) is None


def test_equal_day_score():
    a = dummy()
    c = m.chart("20240308", a)
    keys = list(map(str, range(10)))
    x = m.assess(dict.fromkeys(keys, a), dict.fromkeys(keys, c))
    assert x["standard"]["comparisons"]["still"]["wins"] == 10
    assert not x["gate"]["passed"] and "wind" in x["gate"]["failures"]
    assert x["missed"]["motion"] == 0
