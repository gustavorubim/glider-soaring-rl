"""Weather fidelity, ensemble independence and time-aligned validation proxies."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pilot_panel import PilotPanel
from realism_flights import aggregate, background, discrepancy, metrics
from realism_wind import evaluate

from soaring_rl.envs.observed_wind import catalogue
from soaring_rl.envs.realism import (
    HELD_FLIGHT_DAYS,
    Background,
    RealisticSoaringEnv,
    Response,
    wind_fit,
)


def test_wind_profile_anchors_and_transfer_isolation():
    z, split = catalogue()
    train = {day for day, _ in split["train"]} - HELD_FLIGHT_DAYS
    pred = wind_fit((0, 750))
    assert pred.errors.shape == (len(train), len(z), 2)
    assert not pred.coefficients.flags.writeable
    x = {0: [2.0, 3.0], 750: [-2.0, 8.0]}
    for profile in (pred.mean(x), pred.sample(x, np.random.default_rng(71))):
        np.testing.assert_allclose(profile[np.isin(z, [0, 750])], list(x.values()), atol=1e-12)
    with pytest.raises(ValueError):
        pred.mean({0: (1.0, 2.0)})
    with pytest.raises(ValueError):
        wind_fit((500,))
    report = evaluate()
    assert not train.intersection(report.date)
    assert not set(HELD_FLIGHT_DAYS).intersection(report.date)
    assert np.isfinite(report.select_dtypes(include="number")).all().all()
    assert report.coverage.between(0, 1).all() and report.brier.between(0, 1).all()


def test_advected_gust_matches_independent_energy_audit():
    from overnight.audit import AuditedFlight

    env = RealisticSoaringEnv(Background(at_750=(3.0, -4.0)), max_time=90.0)
    plane = AuditedFlight(PilotPanel(env, groups=()), zero_reward=True)
    try:
        plane.reset(seed=183110000)
        gusts = []
        for _ in range(90):
            _, reward, done, truncated, info = plane.step(np.array([0.35, 0.15]))
            gusts.append(env.wind._turb_z)
            assert reward == 0 and not truncated
            if done:
                break
        assert done and np.std(gusts) > 0.01
        assert info["audit"]["energy_error"] < 1e-6
    finally:
        plane.close()


def test_matching_weather_survives_different_actions_and_cloud_masks():
    envs = []
    for cloud in [0.0, 1.0]:
        e = RealisticSoaringEnv(
            Background(at_750=(2.0, 3.0), cloud_fraction=cloud), task_distance_km=8.0
        )
        e.reset(seed=241)
        envs.append(e)
    blue, cloudy = envs
    assert len(blue.cues.x) == 0 < len(cloudy.cues.x)
    assert blue.state.airspeed == pytest.approx(25.0)
    for _ in range(45):
        blue.step(np.array([0.0, 0.1]))
        cloudy.step(np.array([0.5, -0.2]))
    assert blue.state.x != cloudy.state.x
    np.testing.assert_array_equal(
        blue.thermals._thermal_strength, cloudy.thermals._thermal_strength
    )
    np.testing.assert_array_equal(blue._drift_off, cloudy._drift_off)
    assert blue._baro_drift == cloudy._baro_drift
    assert blue.wind.get_wind(0, 0, 500) == cloudy.wind.get_wind(0, 0, 500)
    assert blue.wind.get_wind(0, 0, 500) != cloudy.wind.get_wind(600, 0, 500)
    assert blue.wind.get_wind_at_altitude(750) == pytest.approx((2.0, 3.0))


def test_repeated_reset_hidden_lift_and_aircraft_response():
    p = Response(1.17, 8.0, 530.0, 4.0, 1.2)
    e = RealisticSoaringEnv(response=p, task_distance_km=8.0, thermal_radius=260.0)
    panel = PilotPanel(e, groups=())

    def sample():
        a, _ = panel.reset(seed=22)
        assert e.changing_sky and e.glider.energy_exchange
        assert e.glider.MASS == 530 and e.glider.MAX_BANK_RATE == pytest.approx(math.radians(8.0))
        assert e._climb_lag == 4.0
        assert e.pilot_altitude == pytest.approx(e.state.alt)
        for _ in range(15):
            b, *_ = panel.step(np.array([0.4, 0.2]))
        assert a.shape == b.shape == (88,)
        measured = e.sensed_lift
        e._current_thermal_lift = 400.0
        assert e._get_observation()[-1] == pytest.approx(measured)
        return a, b, e.pilot_altitude

    first = sample()
    second = sample()
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)


def test_tilt_aging_periodic_wrap_and_compensation():
    e = RealisticSoaringEnv(
        Background(surface=(0.0, 0.0), at_1000=(11.0, -3.0), depth_m=3600.0, convergence_mps=1.0),
        task_distance_km=5.0,
        thermal_density=0.12,
    )
    e.reset(seed=139)
    field = e.thermals
    assert field.tilt(1000.0) == pytest.approx((0.0, 0.0))
    assert math.hypot(*field.tilt(100.0)) > 20
    assert field.get_lift(100, 200, 4000) == 0
    assert field.get_lift(100, 200, 600) == pytest.approx(
        field.get_lift(100 + field.period[0], 200 - field.period[1], 600), abs=1e-8
    )
    assert field.mean_profile[-1] == 0
    strength = field._thermal_strength.copy()
    field.update(180.0)
    assert not np.array_equal(field._thermal_strength, strength)
    assert field.get_statistics()["n_thermals"] == np.count_nonzero(field._thermal_strength)
    np.testing.assert_allclose(
        field.cues.s[: len(field.indices)], field.cloud_strength * field.pulse(110.0)[field.indices]
    )
    field.update(0.0)
    np.testing.assert_array_equal(field._thermal_strength, strength)
    # Zero-mean roll, sink rings and broad return flow should leave no systematic climb.
    x0, y0, x1, y1 = field.bounds
    xs = np.linspace(x0, x1, 96, endpoint=False)
    ys = np.linspace(y0, y1, 96, endpoint=False)
    values = [field.get_lift(x, y, 900.0) for x in xs for y in ys]
    assert abs(np.mean(values)) < 0.03


def test_negative_heat_and_invalid_background():
    e = RealisticSoaringEnv(Background(heat_w_m2=-5.0), task_distance_km=5.0)
    e.reset(seed=2)
    assert not np.any(e.thermals._thermal_strength)
    assert e.thermals.get_lift(0.0, 0.0, 550.0) == 0.0
    for kwargs in [{"at_750": (0.0, np.nan)}, {"depth_m": 0}, {"cloud_fraction": 1.1}]:
        with pytest.raises(ValueError):
            Background(**kwargs)
    with pytest.raises(ValueError):
        Response(lag_s=0.0)
    data = SimpleNamespace(wind_e=2.0, wind_n=-5.0, pbl_m=1200.0, cloud_pct=71.0, heat_w_m2=230.0)
    b = background(data)
    assert b.observations() == {750: (2.0, -5.0)}
    assert b.cloud_fraction == 0.71
    data.wind_e = np.nan
    with pytest.raises(ValueError):
        background(data)


def test_circling_proxies_and_gaps():
    t = np.arange(0, 301.0, 5.0)
    x = 110 * np.cos(t * math.tau / 30)
    y = 110 * np.sin(t * math.tau / 30)
    z = 500 + t * 1.7
    turn = metrics(t, x, y, z)
    assert turn["climb_count"] == turn["encounter"] == 1
    assert turn["climb_rate"] == pytest.approx(1.7)
    assert turn["circle_radius"] == pytest.approx(110.0, rel=0.06)
    keep = (t < 100) | (t > 180)
    assert metrics(*(v[keep] for v in (t, x, y, z)))["climb_count"] == 2
    straight = metrics(t, 30 * t, t * 0, 1000.0 - 0.9 * t)
    assert straight["climb_count"] == 0 and straight["loss_per_km"] == pytest.approx(30.0)
    g = aggregate([turn, straight, None])
    assert g["windows"] == 2 and g["climb_windows"] == 1
    assert discrepancy(g, g) == 0.0
    assert discrepancy(straight, g) > 0
    assert metrics(np.zeros(30), x, y, z) is None


def test_cloud_exposure_requires_a_timestamp_and_an_unbroken_future():
    import pandas as pd
    from realism_report import overhead

    t = np.arange(-360, 601, 5)
    frame = pd.DataFrame(
        dict(
            utc=pd.Timestamp("2026-03-15 18:00", tz="UTC") + pd.to_timedelta(t, unit="s"),
            alt_m=1000.0 + 0.6 * t,
            goes_cloud=1,
            goes_scan_age_s=80.0,
        )
    )
    assert len(overhead(frame)) == 10
    frame.loc[t == 0, "goes_scan_age_s"] = -1.0
    assert len(overhead(frame)) == 9
    # A 5 s offset is still an eligible window. A 15 s delay is too large.
    assert len(overhead(frame[(t < 90) | (t > 120)])) == 8
    cut = frame[(t < 90) | (t > 130)]
    assert len(overhead(cut)) == 7
