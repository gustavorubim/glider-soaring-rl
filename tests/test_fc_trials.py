"""Checks for the offline flight-computer experiments."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from functools import partial
from types import SimpleNamespace

import roll_study as study
from fc_choice import eligible
from fc_eval import Feed, Trial
from fc_filters import wind_filter
from fc_instruments import GROUPS, MASKS, Vario, mc
from fc_score import fit_predict
from fc_train import guides


def test_mc_rejects_infeasible_wind():
    polar = [(34.0, 1.4), (24.0, 0.7)]
    assert mc(polar, 0, 35, 1) == 0
    assert mc(polar, -35, 0, 1) == 0
    assert mc(polar, 0, 25, 1) == 34
    assert mc(polar, 0, 0, 0.2) == 24
    assert mc(polar, 0, 0, 4) == 34


def test_filter_causality():
    raw = np.sin(np.arange(60) / 5)
    changed = raw.copy()
    changed[25:] += 13
    a, b = Vario(), Vario()
    left = np.array([a.update(z) for z in raw])
    right = np.array([b.update(z) for z in changed])
    assert np.array_equal(left[:25], right[:25])
    assert not np.array_equal(left[25:], right[25:])
    air = 23 * np.exp(1j * np.arange(60) * 0.26)
    valid = np.arange(60) < 35
    wind, sd = wind_filter(2 + 1j + air * 0.015, air, valid)
    assert abs(wind[34] - (2 + 1j)) < 0.06
    assert wind[-1] == wind[34] and sd[-1] > sd[34]


def test_masks():
    assert len(MASKS) == 10
    for name in GROUPS:
        assert set(MASKS["no_" + name]) == set(GROUPS) - {name}


def test_prefix_selection():
    fields = "heading bank indicated_alt remaining waypoint_distance".split()
    a = np.array(
        [
            np.arange(50) * 0.25,
            np.full(50, 25),
            np.full(50, 950),
            np.full(50, 2e4),
            np.full(50, 2e3),
        ]
    ).T
    z = dict(fields=fields, trace=a, planning=np.zeros((50, 6)))
    assert eligible(z) == 26
    a[26:, 0:2] = 0
    assert eligible(z) == 26
    a[:26, 1] = 0
    assert eligible(z) is None


def test_conditional_prediction():
    x = np.arange(40).reshape(20, 2)
    y = np.tile([1.0, 0.0, 0.25], (20, 1))
    pred, weight = fit_predict(x, y, x[:2])
    np.testing.assert_allclose(pred, y[:2])
    np.testing.assert_allclose(weight.sum(axis=1), 1)


def test_delayed_packet_and_hidden_weather():
    _, cfg, mode = study.policy("completion")
    args = SimpleNamespace(
        **dict(
            cfg,
            level="night:ordinary",
            sky_profile="shifted",
            speed_guidance=mode,
            instrument_wrapper=partial(Feed, arm="late_dark"),
        )
    )

    def run(change):
        vec = study.run.make_vec(args, 1, None)
        g = next(guides(vec))
        ctrl = Trial(g, "late_dark")
        g.env = ctrl
        vec.seed(112110001)
        obs = vec.reset()
        assert not obs[0, -49:].any()
        stamps = []
        try:
            for _ in range(33):
                stamps.append(g.reading.stamp)
                ctrl.raw = np.array([0.1, 0.2], dtype="f")
                vec.step(ctrl.raw[None, :])
            if change:
                g.unwrapped.thermals._thermal_x += 3000
                g.unwrapped.state.heading += 0.5
            return stamps, ctrl.apply(g.action(ctrl.raw), g.final_active)
        finally:
            vec.close()

    a, x = run(False)
    b, y = run(True)
    assert a == b and a[24:30] == [23] * 6 and a[30] == 29
    np.testing.assert_array_equal(x, y)


def test_no_instrument_control_and_per_frame_mask():
    from fc_instruments import Cockpit

    _, cfg, mode = study.policy("completion")
    args = dict(cfg, level="night:ordinary", sky_profile="shifted", speed_guidance=mode)

    def trace(group):
        hook = partial(Cockpit, group=group) if group else None
        vec = study.run.make_vec(SimpleNamespace(**dict(args, instrument_wrapper=hook)), 1, None)
        vec.seed(113110001)
        frames = [vec.reset()]
        try:
            for _ in range(10):
                frames.append(vec.step(np.array([[0.15, -0.1]], np.float32))[0])
            return np.asarray(frames).reshape(11, 8, -1)
        finally:
            vec.close()

    plain = trace(None)
    base = trace("base")
    full = trace("full")
    chosen = trace("no_center")
    assert base.shape == (11, 8, 78)
    assert np.array_equal(base[:, :, :63], plain)
    assert not base[:, :, 63:].any()
    assert not chosen[:, :, 68:71].any()
    assert np.array_equal(chosen[:, :, :68], full[:, :, :68])
    assert np.array_equal(chosen[:, :, 71:], full[:, :, 71:])
    assert chosen[:, :, 71:].any()


def test_paired_statistics_charge_failed_starts():
    import pandas as pd
    from fc_score import paired

    ref = pd.DataFrame(
        dict(
            seed=[1, 2],
            family=["wind", "wind"],
            outcome=["finished"] * 2,
            seconds=[40, 50],
            finish=[1, 1],
            safe=[1, 1],
            score_time=[0.4, 0.5],
            minimum=[400, 450],
        )
    )
    trial = ref.copy()
    trial.loc[0, ["outcome", "finish", "safe", "score_time", "seconds"]] = [
        "landed_out",
        0,
        0,
        1.0,
        20,
    ]
    trial.loc[1, ["score_time", "seconds"]] = [0.4, 40]
    out = paired(trial.iloc[::-1], ref)
    assert out["lost"] == 1 and out["shared"] == 1 and out["reserve"] == 1
    assert np.isclose(out["time_pct"], -20) and np.isclose(out["deadline_pp"], 25)
