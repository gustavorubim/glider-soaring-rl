"""Causal thermal features, matched scoring and default pilot wiring."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import run
from eval_model import evaluation_args, parse_args
from pilot_inputs import Frame, Instruments, Navigation
from thermal_departures import grouped, visits
from thermal_eval import (
    ALT,
    BANK,
    LIFT,
    REMAIN,
    TAS,
    YAW,
    analyze,
    circle_runs,
    launches,
    selection,
)
from thermal_report import paired
from thermal_skills import CHANNELS, GROUPS, MASKS, SEEDS, ThermalInputs, environment


def frame(t):
    a = Instruments(
        t, 2.0 * t, 22.0 * t, 900.0, 24.0, 0.0, 0.6, 0.25, 2.0, 22.0, 1.0, 1.8, 2.0, 0.0, t
    )
    n = Navigation(0.0, 2300.0, 2300.0, 5000.0, True, 5000.0, 150.0, (), 400.0)
    return Frame(a, n)


def test_group_masks_and_episode_reset():
    panels = {k: ThermalInputs(k) for k in MASKS}
    for t in range(42):
        xs = {k: v.observe(frame(t)) for k, v in panels.items()}
        for k, x in xs.items():
            np.testing.assert_array_equal(x[:63], xs["practice"][:63])
            for name, keys in GROUPS.items():
                where = [CHANNELS.index(f) for f in keys]
                np.testing.assert_array_equal(
                    x[where], xs["combined"][where] if name in MASKS[k] else 0.0
                )
    assert xs["center"][CHANNELS.index("core_right")] == pytest.approx(0.0)
    assert xs["center"][CHANNELS.index("orbit_error_right")] == pytest.approx(-0.96)
    assert xs["center"][CHANNELS.index("core_ahead")] < 0
    p = panels["combined"]
    with pytest.raises(ValueError):
        p.observe(frame(50))
    p.reset()
    np.testing.assert_array_equal(p.observe(frame(0)), ThermalInputs("combined").observe(frame(0)))


def test_positive_turn_and_departure():
    log = np.zeros((121, 9))
    log[:, ALT] = 900.0 + np.clip(np.arange(121) - 10, 0, 32)
    log[:, TAS] = 24
    log[:, REMAIN] = 10000 - 20 * np.arange(121)
    log[6:43, LIFT] = 2.0
    log[11:43, BANK] = 0.6
    log[11:43, YAW] = 0.25
    assert circle_runs(log) == [(10, 42)]
    stats = analyze(log)
    assert stats["opportunities"] == stats["captures"] == stats["exits"] == 1
    assert stats["weak"] == stats["returns"] == 0
    assert stats["progress_m"] == 1200 and stats["gain_sum"] == pytest.approx(32.0)
    log[60:91, YAW] = -0.25
    log[60:91, BANK] = -0.6
    assert analyze(log)["returns"] == 1
    assert grouped(log, 15) == [(10, 42), (59, 90)]
    assert grouped(log, 30) == [(10, 90)]
    long = np.pad(log, ((0, 120), (0, 0)), mode="edge")
    assert visits(long, 15)["restarted"] == 1
    assert visits(long, 30)["restarted"] == 0
    assert visits(log, 30)["eligible"] == 0
    log[:, ALT] = 900.0
    assert analyze(log)["captures"] == analyze(log)["exits"] == 0


def test_distinct_launch_sets():
    a, b = ({r[3] for r in launches(k)} for k in ("validation", "test"))
    assert len(a) == 24 and len(b) == 120 and a.isdisjoint(b)


def test_seed_pairing_keeps_failures_and_excludes_them_from_elapsed_ratio():
    rows = []
    for s in [0, *SEEDS]:
        for i in range(2):
            finish = int(s == 0 or i == 1)
            rows.append(
                dict(
                    arm="baseline" if not s else "center",
                    train_seed=s,
                    seed=i,
                    panel="changing",
                    condition="ordinary",
                    finish=finish,
                    safe=finish,
                    score_time=1 - 0.5 * finish,
                    seconds=120 if not s else 60,
                    circle_s=30 if not s else 15,
                )
            )
    df = pd.DataFrame(rows).sample(frac=1, random_state=2)
    result = paired(df, "center", draws=100)
    assert result["launches"] == 2 and result["paired_runs"] == 6 and result["shared"] == 3
    assert result["time_ratio"] == 0.5 and result["circle_min"] == -0.25
    assert result["finish_pp"] == -50 and result["reserve_pp"] == -50
    assert selection(df) == dict(nominee="center", representatives={"center": SEEDS[1]})


@pytest.mark.parametrize("level", ["night:ordinary", "test:boss", "easy"])
def test_default_evaluator_uses_cockpit(monkeypatch, level):
    monkeypatch.setattr(sys, "argv", ["eval_model.py", "--level", level, "--out", "unused"])
    args = parse_args()
    assert args.agent == "autonomous" and args.speed_guidance == "off"
    vec = run.make_vec(evaluation_args(args), 1, None)
    try:
        vec.seed(139110000)
        obs = vec.reset()
        assert obs.shape == (1, 704)
        assert run.base_env(vec).glider.energy_exchange
        if level == "night:ordinary":
            ref = environment("baseline", level, "changing")
            try:
                ref.seed(139110000)
                np.testing.assert_array_equal(ref.reset(), obs)
                cmd = np.zeros((1, 2))
                np.testing.assert_array_equal(ref.step(cmd)[0], vec.step(cmd)[0])
            finally:
                ref.close()
    finally:
        vec.close()


def test_assisted_is_explicit(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_model.py", "--agent", "completion", "--out", "unused"])
    assert parse_args().speed_guidance == "route"
    monkeypatch.setattr(
        sys, "argv", ["eval_model.py", "--speed-guidance", "route", "--out", "unused"]
    )
    with pytest.raises(SystemExit):
        parse_args()
