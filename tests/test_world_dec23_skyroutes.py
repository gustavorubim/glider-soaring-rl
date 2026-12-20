"""Synthetic fields and declarations only. No flight, archive or aircraft execution."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import world_dec23_skyroutes as r  # noqa: E402

CL = 2 * 361 * 9.81 / (1.225 * 10.5 * (98 / 3.6) ** 2)
POLAR = r.Polar(10.5, 361, 1.03 * CL / 81, 1 / (81 * CL), 60)
COURSE = ((0, 0), (40000, 0))


class Flat:
    age_s = 10800
    received_s = -60

    def __init__(self, **overrides):
        self.calls = []
        self.values = dict(
            valid=True,
            terrain_msl_m=100,
            ceiling_agl_m=1400,
            net_mps=2.0,
            uncertainty_mps=0.5,
            u10_mps=0,
            v10_mps=0,
        )
        self.values.update(overrides)

    def sample(self, x, y, t, *, names):
        assert np.all((0 <= t) & (t <= 32400) & (np.abs(x) <= 72000) & (np.abs(y) <= 72000))
        self.calls.append((x.copy(), y.copy(), t.copy(), names))
        return {k: v(x, y, t) if callable(v) else v for k, v in self.values.items()}


def estimate(fields, course=COURSE, **kwargs):
    opts = dict(start_s=0, deadline_s=18000, polar=POLAR)
    opts.update(kwargs)
    result = r.estimate(fields, course, **opts)
    json.dumps(result, allow_nan=False)
    return result


def direct(fields, **kwargs):
    return estimate(fields, **kwargs)["routes"]["direct"]["nominal"]


def test_declared_points_and_orientation():
    declared = np.array([[2400.0, -6200], [56000, 40000], [-5000, 29000], [2400, -6200]])
    original = declared.copy()
    paths = r.paths(declared)
    assert np.max(np.linalg.norm(np.diff(paths, axis=1), axis=2)) <= 6000
    for path in paths:
        assert all(np.any(np.all(path == pt, axis=1)) for pt in declared)
    np.testing.assert_array_equal(declared, original)
    np.testing.assert_allclose(r.paths(COURSE)[:, 4, 1], [0, 4800, -4800])
    with pytest.raises(ValueError):
        r.paths([[0, 0], [0, 0]])


def test_constant_budget_matches_polar_and_clock():
    fields = Flat()
    result = estimate(fields, start_s=123)
    rec = result["routes"]["direct"]["nominal"]
    assert fields.calls[0][0].shape[0] == 6
    assert len(fields.calls) == 2
    assert result["best"] == dict(nominal="direct", conservative="direct")
    assert result["sensitivity_s"]["direct"] > 0
    assert set(rec) == set(result["baseline"])
    assert result["baseline"]["xc_kmh"] == pytest.approx(80.0)
    assert result["baseline"]["climb_m"] is None
    assert rec["valid"] and not rec["late"]
    assert rec["spacing_m"] is None and rec["thermal_probability"] is None
    tas = 40000 / rec["glide_s"]
    rho = 1.225 * np.exp(-950 / 9200.0)
    a = rho * 10.5 * POLAR.d_cd0 / (2 * 361 * 9.81)
    b = 2 * 361 * 9.81 * POLAR.d_k / (rho * 10.5)
    assert 2 * a * tas**3 - 2 * b / tas == pytest.approx(2.0)
    assert rec["loss_m"] == pytest.approx((a * tas**3 + b / tas) * rec["glide_s"])
    assert rec["climb_m"] == pytest.approx(rec["loss_m"])
    assert rec["climb_s"] == pytest.approx(rec["loss_m"] / 2)
    assert rec["eta_s"] == pytest.approx(123 + rec["climb_s"] + rec["glide_s"])
    left = result["routes"]["left"]["nominal"]
    assert left["distance_km"] > 40
    assert left["xc_kmh"] == pytest.approx(3.6 * 40000 / left["elapsed_s"])


def test_dynamic_time_and_symmetric_course():
    fields = Flat(net_mps=lambda x, y, t: 1.5 + y / 4500.0 + t / 10000.0)
    result = estimate(fields)
    assert result["best"]["nominal"] == "left"
    assert 2 < len(fields.calls) <= 8
    assert not np.array_equal(fields.calls[0][2], fields.calls[1][2])
    assert fields.calls[0][2].min() == 0


def test_wind_level_is_explicit_and_track_relative():
    neutral = direct(Flat())["glide_s"]
    wind = Flat(u10_mps=-5, u925_mps=8, v925_mps=0)
    assert direct(wind)["glide_s"] > neutral > direct(wind, wind_level="925")["glide_s"]
    assert direct(wind, course=COURSE[::-1])["glide_s"] < neutral
    assert direct(wind, wind_level="850")["reason"] == "missing"
    assert direct(Flat(v10_mps=60))["reason"] == "unreachable"
    assert direct(Flat(u10_mps=-60))["reason"] == "unreachable"
    assert direct(Flat(wind_valid=False))["reason"] == "missing"
    with pytest.raises(ValueError):
        direct(wind, wind_level="agl")


def test_unpowered_bridge_and_midpoint_terrain():
    no_lift = Flat(net_mps=-0.2, ceiling_agl_m=0.0)
    assert direct(no_lift)["reason"] == "unreachable"
    assert direct(no_lift, start_msl_m=2200)["climb_s"] == 0
    assert direct(Flat(), start_msl_m=399.0)["reason"] == "unreachable"
    ridge = Flat(terrain_msl_m=lambda x, y, t: 100 + 2000 * (x == 2500))
    assert direct(ridge)["reason"] == "unreachable"
    # Early climb can bridge the last 20 km without support.
    fading = Flat(net_mps=lambda x, y, t: np.where(x >= 20000, 0.0, 2.0))
    assert direct(fading)["valid"]
    fading.values.update(ceiling_agl_m=550)
    assert direct(fading)["reason"] == "unreachable"


def test_keep_late_mask_missing_and_no_optimistic_fallback():
    late = estimate(Flat(), deadline_s=500)
    rec = late["routes"]["direct"]["nominal"]
    assert rec["eta_s"] > 500 and rec["late"] and rec["valid"] and not rec["feasible"]
    assert late["best"]["nominal"] is None
    assert direct(Flat(), start_s=32300)["eta_s"] is None
    # A faster route can still fit when the constant-speed initial guess would not.
    fast = estimate(Flat(u10_mps=12.0), start_s=30800, deadline_s=31000)
    assert fast["baseline"]["reason"] == "missing"
    assert fast["routes"]["direct"]["nominal"]["late"]
    assert direct(Flat(), course=[(0, 0), (72001, 0)])["reason"] == "missing"
    for f in (Flat(valid=False), Flat(u10_mps=np.nan), Flat(terrain_msl_m=np.nan)):
        assert direct(f)["reason"] == "missing"
    f = Flat()
    f.received_s = 60
    assert direct(f)["eta_s"] is None and not f.calls
    f.received_s = -60
    f.age_s = 10801
    assert direct(f)["eta_s"] is None and not f.calls
    result = estimate(Flat(uncertainty_mps=np.nan))
    assert result["routes"]["direct"]["nominal"]["valid"]
    assert result["routes"]["direct"]["conservative"]["reason"] == "missing"
    assert result["sensitivity_s"]["direct"] is None


def test_optional_diagnostics_do_not_change_timing():
    def model(x, y, t):
        return dict(thermal_probability=0.3, spacing_m=6000.0)

    rec = direct(Flat(), thermal_model=model)
    assert rec["thermal_probability"] == pytest.approx(0.3)
    assert rec["spacing_m"] == pytest.approx(6000)
    assert rec["eta_s"] == direct(Flat())["eta_s"]


def test_minimal_persistence_protocol_and_nonconverged():
    class Simple:
        age_s = 10800
        received_s = -60

        def sample(self, x, y, t):
            return Flat().values

    assert direct(Simple()) == direct(Flat())
    # Deterministic discontinuity in the first glide midpoint wind, forces oscillation.
    toggle = Flat(u10_mps=lambda x, y, t: np.where(t > 130, 24.0, -20.0))
    assert direct(toggle)["reason"] == "nonconverged"


def test_synthetic_issued_packet():
    sky = pytest.importorskip("world_dec23_skyfields")
    grid = np.zeros(sky.DAY_SHAPE, float)
    grid[:, 0:4] = np.array([2400, 420, 300, 280])[None, :, None, None]
    day = sky.IssuedDay("florida", "20230210", grid, -60, -60)
    fields = sky.build(day, asof_s=0)
    assert direct(fields)["valid"]
    assert direct(fields, wind_level="925")["valid"]
