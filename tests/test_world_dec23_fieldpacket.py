"""Manufactured first-cycle forecasts. No aircraft, archived data or outcomes."""

import json
from dataclasses import replace

import numpy as np
import pytest
import world_dec23_dayfade as d
import world_dec23_fieldpacket as fp
import world_dec23_profileview as pv
import world_dec23_skyfields as sky

ROUTE = [[0, 0], [0, 30000], [30000, 30000], [30000, 0], [0, 0]]


def cube():
    g = np.empty(sky.DAY_SHAPE, dtype="<f4")
    g[:] = np.array([2000, 300, 300, 287, 50, 35, 1000, 6, 0, 4, 3, 7, 7, 10, 11, 125])[
        None, :, None, None
    ]
    return g


def fields(start=0, g=None):
    return sky.build(
        sky.IssuedDay("synthetic", "20251231", cube() if g is None else g, -60, -60), asof_s=start
    )


def packet(start=0, g=None, route=ROUTE):
    return fp.project(fields(start, g), route, start, 9000)[0]


def read(p, now=0, received=-60, link=True):
    v = fp.receive(p, now=now, received=received, link=link)
    assert json.loads(json.dumps(v, allow_nan=False)) == v
    return v


def test_clocks_levels_and_copies():
    p = packet()
    a = read(p)
    assert a["schema"] == "fieldpacket.1" and a["mode"] == "preflight" and not a["live"]
    assert a["issue"]["age_s"] == 10800 and a["issue"]["receipt_age_s"] == 60
    assert a["wind_levels"] == ["10 m AGL", "925 hPa", "850 hPa"] and not a["pressure_height_known"]
    assert a["units"]["ceiling_agl_m"] == "m AGL"
    assert len(a["samples"]) == 21
    row = a["samples"][5]
    assert row["fields"]["along10"] == pytest.approx(6) and row["fields"][
        "along925"
    ] == pytest.approx(4)
    assert row["north_m"] == 30000 and row["east_m"] == 0
    assert set(row["fields"]) == set(fp.FIELDS)
    row["fields"]["along10"] = -99
    row["flags"]["edge"] = True
    a["plan_m"][0][0] = 777
    assert read(p) == read(packet())


def test_missing_late_and_cached():
    p = packet(6800)
    pre = read(p, 6800)
    missing = read(p, 6800, None)
    assert missing == read(p, 6800, 7140) == read(p, 6800, 11111)
    assert missing["samples"] == [] and missing["issue"] is None
    changed = cube()
    changed[:, 1] = 0
    assert read(packet(6800, changed), 6800, 7140) == missing
    replay = read(p, 7400, -60, False)
    late = read(p, 7400, 7140)
    assert late["samples"] == replay["samples"] == pre["samples"][3:]
    assert late["issue"]["transport_s"] == 7200 and late["issue"]["receipt_age_s"] == 260
    assert replay["issue"]["age_s"] == 18200 and replay["issue"]["receipt_age_s"] == 7460
    assert replay["mode"] == "planned_cache_replay" and not replay["link_up"]
    assert read(p, 7140, 7140)["samples"] and not read(p, 7139.999, 7140)["samples"]


def test_rollover_stale_and_loss():
    p = packet(28800)
    a = read(p, 28800)
    assert a["launch_utc"] == "2026-01-01T00:00:00.000000Z"
    assert a["issue"]["expires_utc"] == "2026-01-01T01:00:00.000000Z"
    assert a["samples"][0]["flags"]["long_lead"]
    assert a["samples"][-1]["flags"]["stale"] and a["samples"][-1]["flags"]["unavailable"]
    assert set(a["samples"][-1]["fields"].values()) == {None}
    assert read(p, 32400)["coverage"] == "delivered"
    assert read(p, 32401)["coverage"] == "expired" and read(p, 32401)["samples"] == []
    assert read(p, 32401, None)["issue"] is None


def test_edge_clip_and_partial_hole():
    g = cube()
    g[:, 1] = -10
    g[:, 9] = np.nan
    a = read(packet(g=g, route=[[0, 0], [80000, 0]]))["samples"]
    assert a[0]["flags"]["negative_heat"] and a[0]["flags"]["direct"]
    assert a[0]["fields"]["along925"] is None and a[0]["fields"]["along10"] == 6
    assert a[0]["fields"]["ceiling_agl_m"] == 0 and not a[0]["flags"]["unavailable"]
    assert a[18]["flags"]["edge"] and not a[18]["flags"]["unavailable"]
    assert a[19]["flags"]["unavailable"] and set(a[19]["fields"].values()) == {None}
    g = cube()
    g[1, 1] = -10
    q = read(packet(g=g))["samples"][0]["flags"]
    assert q["adjacent_only"] and not q["direct"]
    g[:, 2] = np.nan
    b = read(packet(g=g))["samples"][0]
    assert (
        b["flags"]["unavailable"] and b["fields"]["net_mps"] is None and b["fields"]["along10"] == 0
    )


def test_reject_wrong_clocks_and_extra_cycle():
    fc = fields()
    for kw in (dict(issued_s=0), dict(received_s=1), dict(asof_s=1), dict(available=False)):
        with pytest.raises(ValueError):
            fp.project(replace(fc, **kw), ROUTE, 0, 9000)
    with pytest.raises(ValueError):
        sky.IssuedDay("synthetic", "20251231", np.stack([cube(), cube()]), -60, -60)
    for t, r in ((-1, -60), (0, -61), (np.inf, None), (1, np.nan)):
        with pytest.raises(ValueError):
            read(packet(), t, r)


def test_transport_preserves_ancillary_fields_and_missingness():
    course = [[0, 0], [80000, 0]]
    fc = fields()
    product, base, flags = fp.project(fc, course, 0, 9000)
    pkt = read(product)
    rows = pkt["samples"]
    x, y, t = d.schedule(course, 0, 9000)
    extra = fc.sample(x, y, t, names=fp.EXTRA)
    assert pkt["coverage"] == "delivered" and len(rows) == len(t)
    for i, row in enumerate(rows):
        assert (row["east_m"], row["north_m"], row["eta_s"]) == (x[i], y[i], t[i])
        assert row["lead_s"] == t[i] - fc.issued_s
        assert row["valid_utc"] == fp.utc(fc.day, t[i])
    for name in fp.FLAGS:
        np.testing.assert_array_equal([r["flags"][name] for r in rows], flags[name])
    fields_in_packet = (pv.NET, pv.UNC, pv.DEPTH, pv.TOP, *fp.WIND)
    original = ("net", "scale", "depth", "ceiling", *fp.WIND)
    for key, src in zip(fields_in_packet, original, strict=True):
        np.testing.assert_array_equal(np.array([r["fields"][key] for r in rows], float), base[src])
    for key in fp.EXTRA:
        values = [r["fields"][key] for r in rows]
        np.testing.assert_array_equal([v is not None for v in values], np.isfinite(extra[key]))
        np.testing.assert_array_equal(np.array(values, float), extra[key])
