"""Synthetic issued fields with turnpoints, clipping, age and missing coverage."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import world_dec23_profileview as pv
import world_dec23_skyfields as sky

ROUTE = np.array([[0, 0], [15000, 0], [15000, 15000], [0, 15000], [0, 0]], float)


def cube():
    g = np.empty(sky.DAY_SHAPE, dtype="<f4")
    g[:] = np.array([2000, 300, 300, 287, 50, 35, 1000, 6, 0, 4, 3, 7, 7, 10, 11, 125])[
        None, :, None, None
    ]
    return g


def issue(start=0, received=-60, g=None, link=True):
    return sky.build(
        sky.IssuedDay("synthetic", "20000101", cube() if g is None else g, -60, received),
        asof_s=start,
        link_up=link,
    )


def row(fc=None, start=0, route=ROUTE, control=None):
    return pv.profile(fc or issue(start), route, start, 5000, control)


def test_schedule():
    a = row()
    assert a["valid"].all() and not a["edge"].any()
    np.testing.assert_allclose(a["along10"][[0, 5, 10, 15, 20]], [6, 0, -6, 0, 0])
    np.testing.assert_allclose(a["along925"][[0, 5, 10, 15, 20]], [4, 3, -4, -3, -3])
    np.testing.assert_allclose(a["along850"][[0, 5, 10, 15, 20]], [7, 7, -7, -7, -7])
    np.testing.assert_allclose(a["age_h"], np.linspace(3, 3.8, 21))
    np.testing.assert_allclose(row(route=-ROUTE)["along925"], -a["along925"])


def test_missing():
    a, b = row(issue(received=None)), row(issue(received=7140))
    for k in pv.COLUMNS:
        assert np.isnan(a[k]).all() and np.isnan(b[k]).all()
    for c in pv.aggregate([a, b])["columns"]:
        assert c["supported"] == 0 and c["below"] == [0, 0, 0]
        assert all(s == dict(count=0, p10_p50_p90=None) for s in c["values"].values())


def test_cached_and_delay():
    assert pv.aggregate([row(issue(link=False))]) == pv.aggregate([row()])
    assert pv.aggregate([row(start=7139), row(start=7140)])["delivered_late"] == 1


def test_no_pressure():
    g = cube()
    g[:, 9:13] = np.nan
    r = pv.aggregate([row(issue(g=g))])
    for c in r["columns"]:
        assert c["supported"] == 1 and c["values"]["along10"]["count"] == 1
        assert all(c["values"][k]["count"] == 0 for k in ("along925", "along850"))


def test_weak_preserved():
    g = cube()
    g[:, 1] = -10
    a = row(issue(g=g))
    assert (a["ceiling"] == 0).all() and a["clipped"].all()
    b = row()
    assert (b["ceiling"] > 0).all()
    col = pv.aggregate([a, b, row(issue(received=None))])["columns"][0]
    assert col["values"]["ceiling"]["count"] == 2 and col["below"][1] == 1
    assert np.isclose(col["values"]["ceiling"]["p10_p50_p90"][1], b["ceiling"][0] / 2)


def test_outside():
    a = row(start=32400)
    assert a["valid"][0] and not a["valid"][1:].any()
    assert all(np.isnan(a[k][1:]).all() for k in pv.COLUMNS)
    b = row(route=np.array([[0, 0], [78000, 0]]))
    assert b["edge"].any() and not b["valid"][-1]


def test_both_cycles():
    g = np.stack([cube(), cube()])
    with pytest.raises(ValueError):
        issue(g=g)
    a = row(issue(g=g[0]))
    g[1] = np.nan
    assert pv.aggregate([a]) == pv.aggregate([row(issue(g=g[0]))])


@pytest.mark.parametrize(
    "fault",
    [
        "time",
        "risk",
        "mask",
        "missing",
        "clock",
        "issue",
        "sink",
        "unit",
        "extra",
        "depth",
        "top",
        "wind",
        "net",
        "flag",
    ],
)
def test_contract(fault):
    fc = issue()
    control = pv.d.predict(fc, ROUTE, 0, 5000)
    row(fc, control=control)
    if fault == "time":
        control["times"][2] += 1
    elif fault == "risk":
        control["profiles"]["moving"]["risk"] += 0.2
    elif fault == "mask":
        control["profiles"]["moving"]["mask"][2] = False
    elif fault == "missing":
        fc = issue(received=None)
    elif fault == "clock":
        fc = replace(fc, asof_s=4)
    elif fault == "issue":
        fc = replace(fc, issued_s=-15000)
    elif fault == "sink":
        fc = replace(fc, turn_sink_mps=1.1)
    else:
        orig = fc

        def sample(*a, **kw):
            d = orig.sample(*a, **kw)
            if fault == "extra":
                d["unknown"] = d["valid"]
            if fault == "depth":
                d[pv.DEPTH][2] = -3
            if fault == "top":
                d[pv.TOP][3] = 4501
            if fault == "wind":
                d["v850_mps"][4] = 152
            if fault == "net":
                d[pv.NET][1] = np.inf
            if fault == "flag":
                d["clipped"] = d["clipped"].astype(int)
            return d

        units = dict(orig.units)
        if fault == "unit":
            units[pv.TOP] = "ft"
        fc = SimpleNamespace(
            **{
                k: getattr(orig, k)
                for k in (
                    "asof_s",
                    "issued_s",
                    "published_s",
                    "received_s",
                    "turn_sink_mps",
                    "available",
                )
            },
            units=units,
            sample=sample,
        )
    with pytest.raises(ValueError):
        row(fc, control=control)


def test_forbid_outcome():
    with pytest.raises(ValueError):
        pv.aggregate([dict(row(), outcome=True)])
