"""Checks on the batched world: physics, honest inputs, autopilot, maps and networks.

Everything runs on small made-up weather, so no downloaded forecast is needed.
"""

import hashlib
import json
import math

import numpy as np
import pytest
import torch

from soaring_rl.world import air, cockpit, feeds, fleet, policy
from soaring_rl.world import flight as f
from soaring_rl.world.classic import classic
from soaring_rl.world.gliders import TRAINING, coefficients, density, polar, sink
from soaring_rl.world.les import LES

S, Q = f.S, f.Q
WIND = (5.0, -3.0)
IN = {n: i for i, n in enumerate(cockpit.NAMES)}
STILL = np.zeros((1, 2, 2, 2, 2), np.int16), np.ones((1, 5))


def weather(path=None):
    """Four uniform days with cumulus, two per split."""
    w = np.zeros((4, 2, 10, 13, 24, 24), np.float32)
    for k, v in {f.ZI: 1700, f.WST: 2.4, f.LCL: 1300, f.CLOUD: 20, f.ELEV: 100}.items():
        w[:, :, :, k] = v
    for k in (f.U0, f.U1, f.U2, f.U3):
        w[:, :, :, k], w[:, :, :, k + 1] = WIND
    meta = dict(
        region=np.array(["illinois", "florida"] * 2), day=np.array(["20240601", "20240601", "20250601", "20250601"]),
        split=np.array(["train", "train", "val", "val"]), season=np.ones(4), low_cloud=np.full((4, 10), 20.0),
    )  # fmt: skip
    return w, meta


@pytest.fixture(autouse=True)
def synthetic(monkeypatch):
    monkeypatch.setattr(fleet, "prepare", weather)
    monkeypatch.setattr(fleet.Book, "_cache", fleet.Book())
    monkeypatch.setattr(fleet, "_STARTS", {})


def make(n=16, seed=5, **kw):
    return fleet.Fleet(n, seed=seed, reward=dict(fleet.REWARD), **kw)


def cruise(flt, steps):
    for _ in range(steps):
        flt.step(*classic(flt.observe(), use_map=False))
        flt.finish()
    return flt


def lone(wind=(0.0, 0.0), h=900.0, glider=0):
    """One glider with perfect instruments and an exact polar, in smooth air over flat ground at sea level."""
    s, p, sky = np.zeros(f.NS), np.zeros(f.NP), np.zeros(len(air.SKY))
    area, mass, cd0, k, vne, clmax = polar(glider)
    for n, v in dict(drag=1, area=area, mass=mass, cd0=cd0, k=k, vne=vne, clmax=clmax, lag=1, ias_bias=1, d_mass=mass, d_cd0=cd0, d_k=k,
                     roll=0.4, v_top=0.8 * vne, n_wp=1, km=50, limit=7200).items():  # fmt: skip
        p[Q[n]] = v
    for n, v in dict(h=h, gh=h, v=28, tas=28, ias=28, wst=2, top=1500, we=wind[0], wn=wind[1], p00=1, p11=1, gvy=28 + wind[1], gvx=wind[0]).items():
        s[S[n]] = v
    for k in range(4):
        s[S[f"u{k}"]], s[S[f"v{k}"]] = wind
    sky[air.CELL], sky[air.PERIOD] = 1000, 1000
    return s, p, sky


def tick(s, p, sky, cmd, sample=STILL):
    f.second(s, p, sky, *sample, np.zeros((f.CLIMBS, f.NC)), np.array([88172645463325252], np.uint64), 0, np.asarray(cmd, float))


def test_rewards_must_be_explicit():
    with pytest.raises(ValueError):
        fleet.Fleet(2)
    with pytest.raises(ValueError):
        fleet.Fleet(2, reward={"finish": 1.0})


@pytest.mark.parametrize(
    "factor,affected",
    [
        ("width", set()),
        ("strength", {"wmul"}),
        ("drag", {"drag"}),
        ("instruments", {"alt_bias", "te_noise", "ias_bias", "lag"}),
        ("latency", {"delay"}),
    ],
)
def test_one_factor_keeps_task_and_unrelated_errors(factor, affected):
    _, p, k, waypoints, name = fleet.scenario(102)
    _, p2, k2, other, info = fleet.scenario(102, factor=factor)
    assert {key for key, i in Q.items() if p[i] != p2[i]} == affected
    assert set(np.flatnonzero(k != k2)) == ({air.RADIUS} if factor == "width" else set())
    assert name == info
    np.testing.assert_array_equal(waypoints, other)
    with pytest.raises(ValueError, match="normal procedural"):
        fleet.scenario(102, shift=1.0, factor=factor)


def test_independent_altimeter_drift():
    a = make(3, drift_sd=12.0, calibrate_sd=8.0)
    b = make(3, calibrate_sd=8.0)
    c = make(3, drift_sd=12.0)
    np.testing.assert_array_equal(a.pr[:, Q["alt_drift"]], c.pr[:, Q["alt_drift"]])
    np.testing.assert_array_equal(a.st, b.st)
    for flt in (a, b):
        flt.st[:, S["t"]] += 3600
        flt.step(np.zeros(3, dtype=int), np.zeros((3, 5)))
    difference = (a.st[:, S["gh"]] - a.st[:, S["h"]]) - (b.st[:, S["gh"]] - b.st[:, S["h"]])
    np.testing.assert_allclose(difference, a.pr[:, Q["alt_drift"]] * (3610 / 3600), atol=1e-8)


def test_inputs_ignore_hidden_truth():
    flt = cruise(make(estimator=lambda g, due: 0.1 * g.maps[due, :2]), 40)
    before = flt.observe().copy()
    assert np.isfinite(before).all() and (before != 0).any()
    r = np.random.default_rng(0)
    # The clock and the end-of-flight flag sit with the hidden columns but are public.
    hide = [i for i in range(f.INSTRUMENT) if i not in (S["t"], S["done"])]
    flt.st[:, hide] = r.normal(size=(flt.n, len(hide))) * 1000
    public = "day limit t0 field_seed field_prob area d_mass d_cd0 d_k n_wp goal km margin v_top roll cadence clmax".split()
    hide = [i for n, i in Q.items() if n not in public]
    flt.pr[:, hide] = r.normal(size=(flt.n, len(hide))) * 100
    flt.sky[:] = r.normal(size=flt.sky.shape) * 100
    np.testing.assert_array_equal(flt.observe(), before)


def test_inputs_ignore_the_later_forecast_run():
    flt = cruise(make(), 10)
    before = flt.observe().copy()
    flt.book.W = flt.book.W.copy()
    flt.book.W[:, 1, :, : f.ELEV] *= 3
    np.testing.assert_array_equal(flt.observe(), before)


def test_same_seed_same_flight():
    a, b = cruise(make(seed=11), 80), cruise(make(seed=11), 80)
    np.testing.assert_array_equal(a.st, b.st)
    assert not np.array_equal(a.st, cruise(make(seed=1100), 80).st)


def test_changing_weather_after_scan_cannot_rewrite_the_image():
    flt = cruise(make(12, seed=244, estimator=lambda g, due: g.maps[due, :2]), 45)
    flt.pr[:, Q["sat_drop"]] = 0
    rng = flt.feed_rng.copy()
    flt.look()
    image, view = flt.maps.copy(), flt.observe().copy()
    assert (image[:, 2] == 1).all()
    flt.feed_rng[:] = rng
    for key in ("dx", "dy", "wst", "top", "cbase", "u1", "u2", "v1", "v2"):
        flt.st[:, S[key]] = 0
    flt.look()
    np.testing.assert_array_equal(flt.maps, image)
    np.testing.assert_array_equal(flt.observe(), view)


def test_displacement_history_wraps_at_scan_time():
    flt = make(1, seed=71)
    s, p, sky = flt.st[0], flt.pr[0], flt.sky[0]
    s[S["t"]] = 2099.75
    x, y = s[S["dx"]], s[S["dy"]]
    u, v = f.drift(s)
    tick(s, p, sky, [0, 28])
    k = S["scan_0_x"] + 2 * (7 % f.SCANS)
    np.testing.assert_allclose(s[k : k + 2], [x + u * 0.25, y + v * 0.25])


def test_sensor_experiments_preserve_task_and_paired_draws():
    a, b = make(8, alt_bias=40), make(8, alt_bias=-40)
    for k in ("sky", "wx", "wy", "rng", "feed_rng"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    for step in range(2):
        np.testing.assert_allclose(a.st[:, S["gh"]] - b.st[:, S["gh"]], 80)
        # Use the same airspeed and bank commands to isolate the sensor.
        if step == 0:
            for flt in (a, b):
                for s, p, sky in zip(flt.st, flt.pr, flt.sky, strict=True):
                    tick(s, p, sky, [0.0, 28.0])
    c, d = make(8, alt_bias=40, calibrate_sd=8), make(8, alt_bias=-40, calibrate_sd=8)
    np.testing.assert_allclose(c.pr[:, Q["alt_bias"]], d.pr[:, Q["alt_bias"]], atol=1e-10)
    assert c.pr[:, Q["alt_bias"]].std() > 1


def test_shift_mix_replays_individual_draws():
    mix = (0, 0.5, 1, 0.5)
    for seed in range(5):
        a = fleet.scenario(seed, shift=mix)
        b = fleet.scenario(seed, shift=mix[seed % len(mix)])
        for x, y in zip(a[:-1], b[:-1], strict=True):
            np.testing.assert_array_equal(x, y)


def test_guard_counts_only_forced_diversions():
    for margin, kind, expected in ((800, f.CRUISE, 1), (0, f.CRUISE, 0), (800, f.LAND, 0)):
        flt = make(1, guard=margin, seconds=1)
        flt.pr[:, Q["field_prob"]] = 0.0
        flt.st[:, S["gh"]] = flt.st[:, S["gnd"]] + 400
        flt.step([kind], np.zeros((1, 5)))
        assert flt.st[0, S["overrides"]] == expected


def test_teacher_can_observe_truth_without_a_student_map():
    flt = make(8, keep_truth=True)
    assert flt.truth.any()
    assert not flt.lift.any()
    np.testing.assert_array_equal(flt.observe(), make(8).observe())


@pytest.mark.parametrize("glider", range(5))
def test_still_air_energy_follows_the_polar(glider):
    s, p, sky = lone(glider=glider)
    a, b = coefficients(*(p[Q[n]] for n in ("area", "mass", "cd0", "k")), density(s[S["h"]]))
    lost, energy = 0.0, s[S["h"]] + s[S["v"]] ** 2 / 19.62
    for t in range(120):
        v = s[S["v"]]
        tick(s, p, sky, (0.0, 27.0 if t < 60 else 40.0))
        lost += sink(a, b, 0.5 * (v + s[S["v"]]))
    assert s[S["v"]] > 38
    assert energy - s[S["h"]] - s[S["v"]] ** 2 / 19.62 == pytest.approx(lost, rel=0.02)


@pytest.mark.parametrize("side", (1, -1))
def test_turn_radius_direction_and_sink(side):
    s, p, sky = lone()
    for _ in range(10):
        tick(s, p, sky, (0.6 * side, 28.0))
    h, psi, path = s[S["h"]], s[S["psi"]], []
    for _ in range(60):
        tick(s, p, sky, (0.6 * side, 28.0))
        path.append((s[S["x"]], s[S["y"]], s[S["psi"]], s[S["v"]]))
    path = np.array(path)
    v = path[:, 3].mean()
    turned = np.unwrap(np.r_[psi, path[:, 2]])
    assert np.sign(turned[-1] - turned[0]) == side  # right bank turns right: heading grows clockwise
    radius = v * 60 / abs(turned[-1] - turned[0])
    assert radius == pytest.approx(v * v / (9.81 * math.tan(0.6)), rel=0.02)
    assert np.ptp(path[:, 0]) == pytest.approx(2 * radius, rel=0.05)
    a, b = coefficients(*(p[Q[n]] for n in ("area", "mass", "cd0", "k")), density(h))
    assert (h - s[S["h"]]) / 60 == pytest.approx(sink(a, b, v, 1 / math.cos(0.6)), rel=0.03)


def test_wind_filter_finds_the_wind():
    s, p, sky = lone((6.0, -4.0))
    s[S["we"]] = s[S["wn"]] = 0.0
    for _ in range(120):
        tick(s, p, sky, (0.5, 27.0))
    assert abs(s[S["we"]] - 6) < 0.8 and abs(s[S["wn"]] + 4) < 0.8


def test_autopilot_holds_a_track_in_crosswind():
    s, p, sky = lone((8.0, 0.0))
    cmd = np.zeros(2)
    for k in range(150):
        if k == 30:
            x, y = s[S["x"]], s[S["y"]]
        f.autopilot(s, p, np.array([0.3, 0.5, 0.6, 0, 0]), 0.0, cmd)
        tick(s, p, sky, cmd)
    assert math.atan2(s[S["x"]] - x, s[S["y"]] - y) == pytest.approx(0.3, abs=0.03)


@pytest.mark.parametrize("side", (f.LEFT, f.RIGHT))
def test_centring_finds_a_drifting_thermal(side):
    """One smooth bell of lift, 3 m/s in the middle and 220 m wide, met off centre."""
    wind = (5.0, 2.0)
    g = (np.arange(80) - 40) * 50.0
    bell = 3000 * np.exp(-(g[:, None] ** 2 + g[None] ** 2) / 220.0**2)
    vol = np.broadcast_to(bell, (1, 2, 16, 80, 80)).astype(np.int16).copy()
    meta = np.array([[50.0, 100.0, 1e6, 1500.0, 2.0]])
    s, p, sky = lone(wind, h=500.0)
    sky[air.KIND], sky[air.DU], sky[air.DV] = 1.0, *wind
    offset = 110.0 if side == f.LEFT else -110.0
    sky[air.OX] = 2000.0
    sky[air.OY] = 2000.0
    s[S["x"]] = s[S["gx"]] = offset
    s[S["net10"]] = 2.0
    f.begin_circle(s, side)
    cmd, act = np.zeros(2), np.array([0, 0, 0.66, 0, 0], float)
    for k in range(300):
        if k == 180:
            h = s[S["h"]]
        f.autopilot(s, p, act, 0.0, cmd)
        tick(s, p, sky, cmd, (vol, meta))
    climb = (s[S["h"]] - h) / 120
    v = s[S["v"]]
    rad = v * v / (9.81 * math.tan(0.66))
    a, b = coefficients(*(p[Q[n]] for n in ("area", "mass", "cd0", "k")), density(s[S["h"]]))
    best = 3 * math.exp(-((rad / 220) ** 2)) - sink(a, b, v, 1 / math.cos(0.66))
    assert best > 0.8
    assert climb > 0.8 * best
    assert math.hypot(s[S["ex"]] - s[S["dx"]], s[S["ey"]] - s[S["dy"]]) < 60


def test_map_rays_point_the_right_way():
    flt = make(1)
    flt.lift[0] = np.broadcast_to((np.arange(24) - 11.5) / 11.5, (24, 24))  # more lift to the east
    flt.st[0, S["gx"]], flt.st[0, S["gy"]], flt.st[0, S["idx"]] = 0, 0, 0
    flt.lift_at[0] = 0, 0, flt.st[0, S["t"]]
    east = [0, 1, 2, 3]
    for (wx, wy), k in {(0, 3e4): 4, (3e4, 0): 0, (0, -3e4): 12, (-3e4, 0): 8}.items():
        flt.wx[0, 0], flt.wy[0, 0] = wx, wy
        o = flt.observe()[0]
        for r in east:
            rays = o[IN[f"lift_{r}_0"] : IN[f"lift_{r}_0"] + 16]
            assert rays.argmax() == k and rays.argmin() == (k + 8) % 16
    # Later the map has moved downwind with the estimated wind.
    flt.wx[0, 0], flt.wy[0, 0] = 0, 3e4
    flt.st[0, S["we"]], flt.st[0, S["wn"]] = 5.0, 0.0
    now = flt.observe()[0, IN["lift_here"]]
    flt.st[0, S["t"]] += 400
    assert flt.observe()[0, IN["lift_here"]] == pytest.approx(now - 2 / 11.5, abs=1e-3)


def test_relative_bearings():
    flt = make(1)
    s = flt.st[0]
    s[S["gx"]] = s[S["gy"]] = s[S["hdg"]] = s[S["idx"]] = 0
    flt.wx[0, 0], flt.wy[0, 0] = 2e4, 0  # due east, flying north
    s[S["we"]], s[S["wn"]] = 4.0, 0.0
    flt.climbs[0, 0] = 0, -5000, 2.0, 60, s[S["gh"]], 300  # south, so on the right of the line
    o = flt.observe()[0]
    assert o[IN["wp_sin"]] == pytest.approx(1) and abs(o[IN["wp_cos"]]) < 1e-6
    assert o[IN["along"]] == pytest.approx(0.5) and abs(o[IN["cross"]]) < 1e-6
    assert o[IN["climb0_right"]] > 0.4 and abs(o[IN["climb0_ahead"]]) < 1e-6


def test_cloud_picture_is_carried_to_where_the_thermals_are_now():
    flt = cruise(make(24, seed=40), 3)
    for n in ("u_err", "v_err", "sat_drop"):
        flt.pr[:, Q[n]] = 0.0
    flt.sky[:, air.DU], flt.sky[:, air.DV] = WIND
    flt.pr[:, Q["delay"]] = 600.0
    flt.st[:, S["we"]], flt.st[:, S["wn"]] = WIND
    flt.look(truth=True)
    assert (flt.maps[:, 2] == 1).all()

    def match(dx, dy):
        a, b = flt.maps[:, 0, 4:20, 4:20], flt.truth[:, 0, 4 + dy : 20 + dy, 4 + dx : 20 + dx]
        return np.corrcoef(a.ravel(), b.ravel())[0, 1]

    here = match(0, 0)
    assert 0.08 < here < 0.95  # useful, but not the answer
    assert all(here > match(dx, dy) + 0.05 for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3)))


def test_finish_and_failures_are_recorded():
    rows, flt = [], make(32, queue=range(32))
    while any(n is not None for n in flt.names):
        flt.step(*classic(flt.observe(), use_map=False))
        rows += flt.finish()
    assert len(rows) == 32 and {r["seed"] for r in rows} == set(range(32))
    assert {r["outcome"] for r in rows} <= {f.FINISHED, f.FIELD, f.CRASHED, f.TIMEOUT}
    assert all(r["glider"] in [fleet.NAMES[i] for i in TRAINING] if hasattr(fleet, "NAMES") else True for r in rows)
    assert all(0 <= r["done_km"] <= r["km"] + 3 for r in rows)


def test_shaping_adds_up_to_the_start_value():
    """With every other term off and no discount, the rewards sum to minus the first potential."""
    reward = dict.fromkeys(fleet.REWARD, 0.0) | dict(glide=1.0, route=1.0, gamma=1.0)
    flt = fleet.Fleet(8, queue=range(8), reward=reward)
    w = np.array(list(reward.values()))
    start = [f.potential(flt.st[i], flt.pr[i], flt.wx[i], flt.wy[i], w) for i in range(8)]
    total = np.zeros(8)
    while any(n is not None for n in flt.names):
        total += flt.step(*classic(flt.observe(), use_map=False))[0]
        flt.finish()
    np.testing.assert_allclose(total, -np.array(start), atol=1e-6)


def test_plans_round_trip_and_clip():
    flt = make(4)
    act = np.array([[0.5, 2.0, 0.7, 0, 0], [-1.0, 0.0, 0.5, 0, 0], [0.0, 4.0, 0.9, 0, 0], [2.0, 1.0, 0.66, 0, 0]])
    kind, back = policy.plans(np.array([0, 1, 2, 3]), policy.encode(act, flt), flt)
    np.testing.assert_allclose(back, act, atol=1e-6)
    assert kind.tolist() == [0, 1, 2, 3]
    _, wild = policy.plans(kind, np.full((4, 5), 99.0), flt)
    assert (wild[:, :3] <= policy.HIGH[:3] + 1e-9).all()
    # A shift to the right of a line pointing north is east.
    flt.wx[0, 0], flt.wy[0, 0] = flt.st[0, S["gx"]], flt.st[0, S["gy"]] + 1e4
    raw = np.zeros((4, 5))
    raw[:, 4] = 1.0
    out = policy.plans(kind, raw, flt)[1][0]
    assert out[3] == pytest.approx(policy.SCALE[4]) and out[4] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("memory", (0, 16))
def test_network_saves_and_loads(tmp_path, memory):
    p = policy.Pilot(hidden=(32, 16), memory=memory, extra=3)
    p.mask[:5] = 0
    policy.save(p, tmp_path / "p.pt", dict(note="x"))
    q, run = policy.load(tmp_path / "p.pt")
    x = torch.randn(7, cockpit.WIDTH)
    h = torch.zeros(7, memory) if memory else None
    for a, b in zip(p.heads(x, h)[:2], q.heads(x, h)[:2], strict=True):
        torch.testing.assert_close(a, b)
    y = x.clone()
    y[:, :5] += 3  # blanked inputs have no effect
    torch.testing.assert_close(q.heads(y, h)[0], q.heads(x, h)[0])
    assert run == dict(note="x")


def test_log_probability_matches_sampling():
    p = policy.Pilot(hidden=(16,))
    x = torch.randn(64, cockpit.WIDTH)
    kind, raw, lp, _ = p.act(x)
    logits, mu, _, _ = p.heads(x)
    torch.testing.assert_close(p.log_prob(logits, mu, kind, raw), lp)


def test_groups_cover_every_input_once():
    assert len(set(cockpit.NAMES)) == cockpit.WIDTH
    assert sum(s.stop - s.start for s in cockpit.SLICES.values()) == cockpit.WIDTH
    assert feeds.N == cockpit.G_MAP


def test_thermals_stay_below_the_lid():
    *_, sky, _, _ = fleet.scenario(1)
    for z in (0.0, 1300.0, 2000.0):
        assert air.thermals(sky, 100.0, 100.0, z, 5000.0, 0.0, 0.0, 2.4, 1300.0) == 0.0


def test_large_eddy_flow_stays_free_of_divergence():
    les = LES(n=16, dx=100.0, nz=12, zi=600.0, heat=200.0, device="cpu", wind=lambda h: (3 + 0 * h, 0 * h))
    for _ in range(60):
        les.step(les.stable_dt())
    div = (les.right(les.u) - les.u) / les.dx + (les.north(les.v) - les.v) / les.dx + (les.w[1:] - les.w[:-1]) / les.dz
    assert float(les.w.abs().max()) > 1e-3
    assert float(div.abs().max()) < 1e-4 * max(1e-2, float(les.w.abs().max())) + 1e-6
    assert float(les.w[0].abs().max()) == 0.0


def test_thermals_have_no_seams():
    """Lift must change smoothly. A jump means a thermal was cut off where its grid cell ended."""
    for seed in range(12):
        s, p, sky, *_ = fleet.scenario(seed)
        f.refresh(s, p, sky, fleet.Book.load().W)
        top = s[S["top"]]
        w = [air.thermals(sky, x, 300.0 * seed, 0.5 * top, s[0], 0.0, 0.0, s[S["wst"]], top) for x in np.arange(0, 8000, 2.0)]
        assert np.abs(np.diff(w)).max() < 0.25


def test_rising_and_sinking_air_balance():
    total = []
    for seed in range(12):
        *_, sky, _, _ = fleet.scenario(seed)
        g = np.arange(0, 20000, 250.0)
        total.append(np.mean([air.thermals(sky, x, y, 650.0, 2e4, 0.0, 0.0, 2.4, 1300.0) for x in g for y in g]) / 2.4)
    assert abs(np.mean(total)) < 0.03


def test_cumulus_do_not_fill_the_sky():
    flt = cruise(make(24, seed=40), 3)
    flt.pr[:, Q["sat_drop"]] = 0.0
    flt.look()
    flt.look(truth=True)
    assert 0.05 < flt.maps[:, 0].mean() < 0.45


def test_packaged_pilot_flies():
    """The shipped weights load, match this code's inputs and settings, and keep their frozen hash."""
    home = fleet.ROOT / "models/world/pilot.pt"
    pilot, run = policy.load(home)
    assert pilot.config["width"] == cockpit.WIDTH and run["inputs"] == "cockpit/2"
    assert run["tune"] == fleet.TUNE and run["reward_used"] == fleet.REWARD
    frozen = json.loads((fleet.ROOT / "docs/world/frozen.json").read_text())
    assert hashlib.sha256(home.read_bytes()).hexdigest() == frozen["pilots"][frozen["chosen"]]["sha256"]
    flt = make(8)
    for _ in range(5):
        kind, raw, _, _ = pilot.act(torch.as_tensor(flt.observe()), None, greedy=True)
        flt.step(*policy.plans(kind.numpy(), raw.detach().numpy(), flt))
    assert np.isfinite(flt.observe()).all()
