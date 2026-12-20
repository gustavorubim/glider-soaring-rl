"""Pure synthetic fixtures. No simulator, real archive, weather request or flights."""

from datetime import date, timedelta
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
import world_dec23_skyfields as sky


def cube():
    g = np.empty(sky.DAY_SHAPE, dtype="<f4")
    g[:] = np.array([2000, 300, 300, 287, 50, 35, 1000, 6, 0, 4, 3, 7, 7, 10, 11, 125])[
        None, :, None, None
    ]
    return g


def issue(g=None, published=-60, received=-60):
    return sky.IssuedDay("synthetic", "20000101", cube() if g is None else g, published, received)


def build(g=None, **kw):
    return sky.build(issue(g), asof_s=0, **kw)


def pack(rows, grids, names=sky.NAMES, hours=None):
    region, day, split = zip(*rows, strict=True)
    f = BytesIO()
    np.savez_compressed(
        f,
        region=region,
        day=day,
        split=split,
        grid=grids,
        names=names,
        hours=np.arange(16, 26) if hours is None else hours,
    )
    return f.getvalue()


def install(monkeypatch, data):
    """Expose an in-memory compressed fixture and count every member opened."""
    opened = []

    class Source(ZipFile):
        def open(self, member, *args, **kwargs):
            opened.append(member)
            return super().open(member, *args, **kwargs)

    with ZipFile(BytesIO(data)) as z:
        inventory = {f.filename: (f.CRC, f.file_size) for f in z.infolist()}
    monkeypatch.setattr(sky, "_INVENTORY", inventory)
    monkeypatch.setattr(sky, "ZipFile", lambda _: Source(BytesIO(data)))
    return opened


def read(keys):
    return sky.load_many("data/world/hrrr.npz", keys, published_s=-60, received_s=-60)


def test_many_selects_only_requested_dates_one_forward_stream(monkeypatch):
    start = date(2023, 5, 1)
    rows = [("florida", (start + timedelta(days=i)).strftime("%Y%m%d"), "train") for i in range(66)]
    rows[27] = ("florida", "20260101", "test")
    rows[-1] = ("illinois", "20250501", "val")
    grids = np.broadcast_to(cube(), (len(rows), 2, *sky.DAY_SHAPE)).copy()
    grids[:, 1] = np.nan
    grids[:, 0, 0, 15, :, :] = np.arange(len(rows))[:, None, None]
    opened = install(monkeypatch, pack(rows, grids))
    pairs = [row[:2] for i, row in enumerate(rows) if i != 27]
    data = read([*reversed(pairs), pairs[2]])
    assert len(data) == 65 and set(data) == set(pairs) and opened.count("grid.npy") == 1
    for i, (r, d, split) in enumerate(rows):
        if split != "test":
            np.testing.assert_array_equal(data[r, d].grid, grids[i, 0])
    assert not data[pairs[-1]].grid.flags.writeable


def test_later_cycle_and_unselected_date_irrelevant(monkeypatch):
    rows = [("georgia", "20240303", "train"), ("texas", "20250101", "val")]
    grids = np.broadcast_to(cube(), (2, 2, *sky.DAY_SHAPE)).copy()
    answers = []
    for value in (1, 12345):
        grids[0] = value
        grids[1, 1] = value + 1
        install(monkeypatch, pack(rows, grids))
        day = sky.load_issued(
            "data/world/hrrr.npz", "texas", 20250101, published_s=-60, received_s=-60
        )
        answers.append(sky.build(day, asof_s=0))
    for name in sky.UNITS:
        np.testing.assert_array_equal(answers[0].layers[name], answers[1].layers[name])


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [("kansas", "20250210")],
        [("florida", "20200402")],
        [("florida", "20260601")],
        [("florida", "20250231")],
        [("florida", "2024010")],
    ],
)
def test_forbidden_keys_before_open(monkeypatch, bad):
    monkeypatch.setattr(sky, "ZipFile", lambda _: pytest.fail("unexpected file open"))
    with pytest.raises(ValueError):
        read(bad)


@pytest.mark.parametrize("case", ["test", "unknown", "duplicate", "hours", "names", "inventory"])
def test_reject_metadata_before_reading_grid(monkeypatch, case):
    rows = [("texas", "20250301", "val"), ("texas", "20250302", "val")]
    if case == "test":
        rows[1] = ("texas", "20250302", "test")
    if case == "duplicate":
        rows[0] = rows[1]
    if case == "unknown":
        rows[1] = ("texas", "20250303", "val")
    opt = {}
    if case == "names":
        opt["names"] = sky.NAMES[::-1]
    if case == "hours":
        opt["hours"] = np.arange(17, 27)
    opened = install(
        monkeypatch, pack(rows, np.broadcast_to(cube(), (2, 2, *sky.DAY_SHAPE)), **opt)
    )
    if case == "inventory":
        monkeypatch.setattr(sky, "_INVENTORY", {})
    with pytest.raises(ValueError):
        read([("texas", "20250302")])
    assert "grid.npy" not in opened


def test_grid_shape_contract(monkeypatch):
    g = cube()
    with pytest.raises(ValueError):
        issue(np.stack([g, g]))
    with pytest.raises(ValueError):
        issue(g.astype(int))
    rows = [("texas", "20250301", "val")]
    install(monkeypatch, pack(rows, g[None, None]))
    with pytest.raises(ValueError, match="layout"):
        read([rows[0][:2]])


def test_header_and_read_only_snapshot():
    g = cube()
    d = issue(g)
    g[:] = np.nan
    f = sky.build(d, asof_s=17)
    assert f.version == "dec23-skyfields-v1"
    assert (f.issued_s, f.published_s, f.received_s, f.age_s, f.receipt_age_s) == (
        -10800,
        -60,
        -60,
        10817,
        77,
    )
    assert f.cell_m == 6000 and f.centres_m[0] == -69000 and f.centres_m[-1] == 69000
    np.testing.assert_array_equal(f.valid_s, np.arange(10) * 3600)
    assert set(f.units) == set(f.layers) == set(f.missing) == set(f.clipped)
    for k, layer in f.layers.items():
        assert layer.shape == (10, 24, 24)
        np.testing.assert_array_equal(f.missing[k], ~np.isfinite(layer))
        assert not np.any(f.clipped[k] & f.missing[k])
        for arr in (layer, f.missing[k], f.clipped[k]):
            with pytest.raises(ValueError):
                arr.setflags(write=True)
    assert np.isfinite(f.layers["wstar_mps"]).all()
    with pytest.raises(TypeError):
        f.layers["bad"] = None
    with pytest.raises(ValueError):
        d.grid.setflags(write=True)
    assert not hasattr(f, "grid")


@pytest.mark.parametrize("p,r", [(-10801, -60), (-60, -61), (np.nan, 0), (-60, np.inf)])
def test_invalid_release(p, r):
    with pytest.raises(ValueError):
        issue(published=p, received=r)


@pytest.mark.parametrize(
    "kwargs", [dict(asof_s=np.nan), dict(asof_s=0, turn_sink_mps=-1), dict(asof_s=0, link_up=1)]
)
def test_invalid_snapshot(kwargs):
    with pytest.raises(ValueError):
        sky.build(issue(), **kwargs)


def test_pending_absent_cached_and_expired():
    pending = issue(published=-600, received=120)
    for d in (pending, issue(received=None)):
        f = sky.build(d, asof_s=119)
        assert f.age_s is f.received_s is f.published_s is f.issued_s is None
        assert not f.available and not f.sample(0, 0, 150)["valid"]
        assert all(np.isnan(v).all() for v in f.layers.values())
    fresh = sky.build(pending, asof_s=120)
    outage = sky.build(pending, asof_s=800, link_up=False)
    assert outage.available and not outage.link_up and outage.received_s == 120
    assert outage.receipt_age_s == 680 and outage.age_s == 11600
    assert fresh.available
    for name in fresh.layers:
        np.testing.assert_array_equal(fresh.layers[name], outage.layers[name])
    expired = sky.build(pending, asof_s=32401)
    assert not expired.available and expired.received_s == 120
    assert not expired.sample(0, 0, 32400)["valid"]


def test_thermodynamics_threshold_and_terrain():
    f = build()
    s = f.sample(0, 0, 0)
    w = (9.81 * 2000 * 300 / (1.15 * 1005 * 300)) ** (1 / 3)
    assert all(isinstance(v, np.ndarray) and v.shape == () for v in s.values())
    assert s["valid"] and s["wind_valid"] and not s["clipped"]
    assert s["wstar_mps"] == pytest.approx(w)
    assert s["net_mps"] == pytest.approx(w - 1)
    assert s["lcl_agl_m"] == s["base_agl_m"] == s["ceiling_agl_m"] == 1625
    assert s["terrain_msl_m"] == 125 and s["cape_jkg"] == 1000
    assert s["potential_m2s2"] == pytest.approx(w**2)
    assert s["total_cloud_pct"] == 50 and s["low_cloud_pct"] == 35
    g = cube()
    g[:, 3] = 260
    blue = build(g).sample(0, 0, 0)
    assert np.isnan(blue["base_agl_m"]) and blue["lcl_agl_m"] == 5000
    r = blue["ceiling_agl_m"] / 2000
    assert 0.5 < r < 1 and w * np.sqrt(4 * r * (1 - r)) - 1 == pytest.approx(0.5)
    assert build(g, turn_sink_mps=4).sample(0, 0, 0)["ceiling_agl_m"] == 0
    g[:, 3] = 299
    humid = build(g).sample(0, 0, 0)
    assert humid["base_agl_m"] == 125
    assert humid["net_mps"] == pytest.approx(w * np.sqrt(4 * (125 / 2000) * (1 - 125 / 2000)) - 1)
    assert humid["ceiling_agl_m"] == 0


def test_wind_pairs_pressure_and_convergence():
    g = cube()
    g[:, 7] = 6 - sky.CENTRES_M[None, None, :] * 1e-5
    g[:, 8] = 3 - sky.CENTRES_M[None, :, None] * 2e-5
    f = build(g)
    s = f.sample(0, 0, 0)
    assert s["u10_mps"] == pytest.approx(6, abs=1e-6)
    assert s["v10_mps"] == pytest.approx(3, abs=1e-6)
    assert s["convergence_s"] == pytest.approx(3e-5, abs=1e-9)
    assert s["shear925_850_mps_per_100hpa"] == pytest.approx(5 / 0.75)
    assert s["shear850_700_mps_per_100hpa"] == pytest.approx(5 / 1.5)
    assert np.isnan(f.sample(69000, 0, 0)["convergence_s"])
    assert 0 < s["street_score"] < 1
    with pytest.raises(ValueError):
        f.sample(0, 0, 0, names="u1000m_mps")


def test_street_axis_wrap_and_calm():
    g = cube()
    g[:, 8, :, :12] = -0.1
    g[:, 8, :, 12:] = 0.1
    s = build(g).sample(0, 0, 0)
    assert abs(np.sin(s["street_axis_rad"])) < 1e-8
    g[:, 7:9] = 0
    calm = build(g).sample(0, 0, 0)
    assert np.isnan(calm["street_axis_rad"]) and np.isnan(calm["street_score"])
    assert calm["wind_valid"] and calm["convergence_s"] == 0


def test_clipping_and_missing_propagation():
    g = cube()
    g[0, 0] = 5000
    g[0, 1] = -40
    g[1, 1] = 1000
    g[2, 3] = 301
    g[3, 3] = 310
    g[4, 9] = -10000
    g[5, 7] = np.nan
    g[6, 4] = 101
    f = build(g)
    s = f.sample(0, 0, np.arange(10) * 3600)
    assert s["clipped"][:3].all() and s["valid"][:3].all()
    assert s["depth_agl_m"][0] == 4500 and s["heat_wm2"][0] == 0 and s["heat_wm2"][1] == 700
    assert s["net_mps"][0] == -1 and s["ceiling_agl_m"][0] == 0
    assert s["base_agl_m"][2] == 0 and s["lcl_agl_m"][2] == 0
    assert not s["valid"][3] and np.isfinite(s["wstar_mps"][3])
    assert s["valid"][4] and np.isnan(s["u925_mps"][4]) and np.isnan(s["v925_mps"][4])
    assert np.isnan(s["shear925_850_mps_per_100hpa"][4])
    assert s["valid"][5] and not s["wind_valid"][5]
    assert np.isnan(s["convergence_s"][5]) and np.isnan(s["street_score"][5])
    assert s["valid"][6] and np.isnan(s["total_cloud_pct"][6])


def test_trend_uncertainty_and_interpolation():
    g = cube()
    g[:, 1] = np.arange(1, 11)[:, None, None] ** 3 * 0.5
    g[:, 15] = (
        np.arange(10)[:, None, None] * 100
        + sky.CENTRES_M[None, :, None] / 1000
        + sky.CENTRES_M[None, None, :] / 2000
    )
    f = build(g)
    s = f.sample(6000, 12000, 1800, names=("terrain_msl_m", "trend_mps_h"))
    assert s.keys() == {"terrain_msl_m", "trend_mps_h", "valid", "wind_valid", "edge", "clipped"}
    assert s["terrain_msl_m"] == 65
    expected = (9.81 * 2000 * 0.5 / (1.15 * 1005 * 300)) ** (1 / 3)
    np.testing.assert_allclose(f.layers["trend_mps_h"], expected)
    flat = build()
    u = flat.layers["uncertainty_mps"][:, 0, 0]
    assert u[0] >= 0.26
    np.testing.assert_allclose(np.diff(u), 0.02)
    g[2, 1] = np.nan
    gap = build(g).sample(0, 0, 3600)
    assert np.isnan(gap["trend_mps_h"]) and np.isfinite(gap["uncertainty_mps"])


def test_no_interpolation_through_missing_corner_or_past():
    g = cube()
    g[0, 1, 12, 12] = np.nan
    f = build(g)
    s = f.sample([-3000, 0, 3000, 0], 3000, [0, 0, 0, 3600], names="heat_wm2")
    assert s["valid"].tolist() == [True, False, False, True]
    assert s["wind_valid"].all()
    assert np.isnan(s["heat_wm2"][1:3]).all()
    later = sky.build(issue(), asof_s=200)
    assert later.sample(0, 0, [199, 200])["valid"].tolist() == [False, True]


def test_domain_broadcast_and_outer_halves():
    f = build()
    x = np.array([-72001, -72000, -69000, 69000, 72000, 72001, np.nan, np.inf])
    s = f.sample(x, 0, np.array([-1, 0, 32400, 32401])[:, None])
    assert s["net_mps"].shape == (4, 8)
    assert np.isnan(s["net_mps"][[0, 3]]).all()
    assert np.isnan(s["net_mps"][:, [0, 5, 6, 7]]).all()
    np.testing.assert_array_equal(s["valid"][1], [0, 1, 1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(s["edge"][1], [0, 1, 0, 0, 1, 0, 0, 0])
    assert f.sample(0, [72000, -72001], 0)["valid"].tolist() == [True, False]


def test_no_usable_top_in_weak_interpolated_air():
    g = cube()
    g[:, 1, :, :12] = 0
    f = build(g)
    s = f.sample(-2000, 0, 0)
    assert s["valid"] and s["net_mps"] < 0.5 and s["ceiling_agl_m"] == 0
    assert f.sample(-2000, 0, 0, names="ceiling_agl_m")["ceiling_agl_m"] == 0


def test_explicit_mask_and_scenario_clocks():
    g = np.ma.array(cube(), mask=False)
    g.mask[0, 1, 12, 12] = True
    f = build(g)
    assert not f.sample(3000, 3000, 0)["valid"]
    assert f.origin_utc_hour == 16 and not f.publication_measured and not f.receipt_measured
    with pytest.raises(TypeError):
        sky.build(g, asof_s=0)
