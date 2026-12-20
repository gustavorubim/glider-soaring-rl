"""Manufactured data for status indicators and concordance checks."""

from dataclasses import replace

import numpy as np
import pytest
import world_dec23_clipaudit as a
import world_dec23_dayfade as d
import world_dec23_skyfields as sky


def cube():
    g = np.empty(sky.DAY_SHAPE, dtype="<f4")
    g[:] = np.array([2000, 300, 300, 287, 50, 35, 1000, 6, 0, 4, 3, 7, 7, 10, 11, 125])[
        None, :, None, None
    ]
    return g


def packet(g=None, start=0, recv=-60):
    return sky.build(
        sky.IssuedDay("synthetic", "20000101", cube() if g is None else g, -60, recv), asof_s=start
    )


@pytest.mark.parametrize(
    "field,v,tag",
    [
        (1, -5, "negative_heat"),
        (1, 750, "high_heat"),
        (0, 6500, "deep_layer"),
        (3, 301, "dewpoint"),
    ],
)
def test_sources(field, v, tag):
    g = cube()
    g[2, field] = v
    q, _, _ = a.quality(packet(g), 0, 0, np.arange(5) * 3600)
    assert q["direct"].tolist() == [False, False, True, False, False]
    assert np.array_equal(q[tag], q["direct"])
    assert q["adjacent_only"].tolist() == [
        False,
        tag != "dewpoint",
        False,
        tag != "dewpoint",
        False,
    ]
    assert not q["unavailable"].any()


@pytest.mark.parametrize("k,v", [(0, 4500), (1, 0), (1, 700), (3, 300)])
def test_threshold_not_clipped(k, v):
    g = cube()
    g[:, k] = v
    q, _, _ = a.quality(packet(g), 0, 0, np.arange(10) * 3600)
    assert not q["clipped"].any()


def test_overlaps_and_interpolation():
    g = cube()
    g[0, 1, 11, 11] = -1
    g[0, 0, 11, 11] = 4700
    g[1, 1] = 800
    q, _, _ = a.quality(packet(g), [0, 3000, 0], 0, [0, 0, 1800])
    assert q["negative_heat"].tolist() == q["deep_layer"].tolist() == [True, False, True]
    assert q["high_heat"].tolist() == [False, False, True]
    assert q["adjacent_only"].tolist() == [False, True, False]
    assert q["adjacent_heat"].all() and q["clipped"].all()


def test_missing_expired_and_lead():
    now = np.array([0, 21600, 21601, 32400, 32401.0])
    q, _, _ = a.quality(packet(), 0, 0, now)
    assert q["long_lead"].tolist() == [False, False, True, True, False]
    assert q["unavailable"].tolist() == q["stale"].tolist() == [False] * 4 + [True]
    assert not q["delayed"].any() and not q["lost"].any()
    for fc in (packet(recv=None), packet(recv=60), packet(start=32401)):
        x, _, _ = a.quality(fc, 0, 0, now)
        assert x["unavailable"].all() and not x["clipped"].any()
        assert x["stale"].all() == (fc.asof_s > 32400)
    z, _, _ = a.quality(packet(start=7140), [70000, 74000], 0, 8000)
    assert z["delayed"].tolist() == z["edge"].tolist() == [True, False]
    assert z["unavailable"].tolist() == [False, True]
    with pytest.raises(ValueError):
        a.quality(replace(packet(), age_s=1), 0, 0, now)


def test_invalid_dewpoint():
    g = cube()
    g[:, 3] = 303
    z, _, _ = a.quality(packet(g), 0, 0, np.arange(10) * 3600)
    assert z["unavailable"].all() and not z["dewpoint"].any() and not z["uncertain"].any()


def test_profile():
    points = np.array([[0, 0], [30000, 0], [0, 0]], float)
    rows = []
    for v in [300, -5]:
        g = cube()
        g[2, 1] = v
        fc = packet(g)
        old = d.predict(fc, points, 0, 7200)
        rows.append(a.record(fc, points, 0, 7200, old))
        old["profiles"]["moving"]["clipped"][-1] = not old["profiles"]["moving"]["clipped"][-1]
        with pytest.raises(ValueError):
            a.record(fc, points, 0, 7200, old)
    frozen = a.freeze(rows)
    assert frozen["clean"] == [True, False]
    assert frozen["profiles"]["static"]["anywhere"]["clipped"] == 0
    assert frozen["profiles"]["moving"]["columns"][-1]["adjacent_only"] == 1


def sample():
    i = np.arange(200)
    y = np.broadcast_to((i % 2 == 1).astype(int), (2, 5, len(i))).copy()
    static = np.full(len(i), 0.5)
    clean = (i // 2) % 2 == 0
    moving = np.where(clean, i % 2, 1 - i % 2).astype(float)
    return y, moving, static, i // 10, clean


def test_paired_fallback():
    y, m, s, g, c = sample()
    got = a.sensitivity(y, m, s, g, c, 128)
    assert got["original"]["contrast"]["value"] == 0
    assert got["clean"]["contrast"]["value"] == 0.5 and got["clean"]["positive"]
    assert got["flagged"]["contrast"]["value"] == -0.5 and not got["flagged"]["positive"]
    assert got["fallback"]["starts"] == 200 and got["fallback"]["contrast"]["value"] == 0.375
    assert got["fallback"]["static"] == 0.5 and got["clean"]["starts"] == 100
    scores = dict(moving=m, static=s, origin=m, clock=m, shifted=m)
    past = d.inference(y, scores, g, 128)
    np.testing.assert_allclose(
        past["contrasts"]["static"]["ci975"], got["original"]["contrast"]["ci975"]
    )
    with pytest.raises(ValueError):
        a.sensitivity(y, m, s, g, np.ones_like(c), 32)
