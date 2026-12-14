"""Contracts for the day-gated evaluation, independent of locally trained models."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from season import CHALLENGES, EXTREMES, REPORT, Sky, context, model_name, plan, table
from season_score import BASE, Turns, launches, tasks
from season_train import draw, make_view, training
from season_weather import calendar


def forecasts():
    return {h: (1.0, 0.0, 1500.0, 20.0, 300.0) for h in range(17, 24)}


def test_timing_rules_and_declines():
    wx = forecasts()
    p = plan("20250502", "test", wx)
    assert (p.hour, p.close, p.km) == (17, 23, 120)
    wx[17] = (11.0, 0.0, 1500.0, 20.0, 300.0)
    assert plan(p.day, p.split, wx).hour == 18
    for h in range(19, 24):
        wx[h] = (0.0, 0.0, 400.0, 20.0, 30.0)
    assert plan(p.day, p.split, wx) is None
    wx[17] = wx[18]
    p = plan(p.day, p.split, wx)
    assert p.km == 35 and p.close == 19


def test_weather_inventory_and_whole_dates():
    data = table()
    dates = {d for d, _ in calendar()}
    log = json.loads((REPORT / "inventory.json").read_text())
    assert {r["day"] for r in log} == dates and len(log) == len(dates) == 180
    assert set(data) == {r["day"] for r in log if r["status"] == "ok"}
    assert all(len(r["hashes"]) == 11 for r in log if r["status"] == "ok")
    assert len(data) == 162
    assert set(table("training-weather.csv")) == {d for d in data if d.startswith("2023")}
    assert all(data[d] == row for d, row in table("training-weather.csv").items())
    for d, (_, p, split) in data.items():
        assert (split == "test") == d.startswith("2025")
        if p:
            assert 30 <= p.km <= 120 and p.km % 5 == 0 and 17 <= p.hour < p.close <= 23
    assert all(p.split == "train" for _, p in training())
    assert len(launches("test")) == 35


def test_calibration_selects_only_development_dates():
    df = pd.read_csv(REPORT / "calibration.csv")
    fit = df[df.split == "development"]
    assert fit.day.nunique() == 7
    assert model_name() == fit.groupby("mode").loss.mean().idxmin()
    assert set(fit.day).isdisjoint(df[df.split != "development"].day)


def test_locked_declarations():
    df = pd.read_csv(REPORT / "offers.csv", dtype={"day": str})
    assert len(df) == df.day.nunique() == len(table())
    for r in df.itertuples():
        wx, p, s = table()[r.day]
        assert r.split == s
        assert r.launch == int(p is not None)
        if p:
            assert (p.hour, p.close, p.km, p.points) == (r.hour, r.close, r.km, r.points)


@pytest.mark.parametrize("seed", [381000000, 382000000, 383000000])
def test_block_and_date_sampling(seed):
    for start in (0, 10, 20):
        jobs = [draw(seed, j) for j in range(start, start + 10)]
        assert Counter(j[2] for j in jobs) == dict(primary=6, challenge=3, stress=1)
        assert all(j[1].split == "train" for j in jobs)


def test_weather_perturbation_not_in_context():
    wx, p = training()[0]
    seed = 378000001
    a = make_view(p, wx, seed, "normal", "cockpit", "ppo")
    b = make_view(p, wx, seed, "weaker", "cockpit", "ppo")
    x, _ = a.reset(seed=seed)
    y, _ = b.reset(seed=seed)
    assert a.unwrapped.background.strength_scale > b.unwrapped.background.strength_scale
    np.testing.assert_array_equal(x[-7:], y[-7:])
    np.testing.assert_array_equal(x[-7:], context(p, wx))
    assert a.unwrapped.task.total_distance == pytest.approx(p.km * 1000)
    assert a.unwrapped.max_time == (p.close - p.hour) * 3600


def test_panel_separation():
    panels = [
        {seed for _, seed in launches(split)}
        for split in ("validation", "confirm", "probability", "test")
    ]
    assert len(set.union(*panels)) == sum(map(len, panels))
    main = list(tasks("test", BASE))
    assert len(main) == 70
    assert {j[3] for j in tasks("challenge", BASE)} == set(CHALLENGES)
    assert {j[3] for j in tasks("stress", BASE)} == set(EXTREMES)
    assert len(list(tasks("regression", BASE))) == 48


def test_no_plume_heating_and_turn_metrics():
    wx, p = training()[0]
    env = Sky(p, wx, 378000002, "still")
    env.reset(seed=378000002)
    np.testing.assert_array_equal(env.thermals.peak, 0.0)
    t = Turns()
    t.in_turn, t.gain = 19, 100.0
    t.end()
    t.in_turn, t.gain = 20, -10.0
    t.end()
    t.in_turn, t.gain = 40, 40.0
    stats = t.stats()
    assert stats["flat_s"] == 20 and stats["turn_s"] == 60 and stats["turn_gain"] == 30


def test_published_training_and_selection():
    from season_report import read
    from season_score import selection
    from season_train import RECIPES, SEEDS

    rows = json.loads((REPORT / "training.json").read_text())["runs"]
    assert len(rows) == len(RECIPES) * len(SEEDS)
    assert {(r["recipe"], r["train_seed"]) for r in rows} == {
        (n, s) for n in RECIPES for s in SEEDS
    }
    hashes = json.loads((REPORT / "test.json").read_text())["models"]
    for r in rows:
        assert r["updates"] > 0 and sum(r["tiers"].values()) == r["episodes"] + 1
        assert hashes[f"{r['recipe']}-{r['train_seed']}"] == r["sha256"]
    assert selection(read("validation")) == json.loads(
        (REPORT / "representatives.json").read_text()
    )


def test_published_flight_coverage_and_credits():
    from season_report import audit_rows, read

    audit_rows()
    main = read("test")
    assert len(main) == 35 * 32
    paired = read("paired")
    for (name, seed), group in main.groupby(["name", "train_seed"]):
        entry = paired[
            (paired.panel == "test") & (paired.name == name) & (paired.seed == seed)
        ].iloc[0]
        assert entry.finishes + entry.landouts + entry.timeouts == 35
        assert (
            entry.reserve_finishes == ((group.min_alt >= 300) & (group.outcome == "finished")).sum()
        )
        assert entry.km_per_offer == pytest.approx(
            group.loc[group.outcome == "finished", "km"].sum() / 60
        )


def test_virtual_destinations_and_predictions():
    from season_report import read

    options = read("options")
    assert (options.loc[options.destination != "course", "finish"] == 0).all()
    assert (options.finish + options.diverted == (options.outcome == "finished")).all()
    scores = read("probabilities")
    assert len(scores) == 70 and scores.p.between(0, 1).all()
    assert set(scores.day).isdisjoint(read("probability").day)
    np.testing.assert_allclose(scores.brier, (scores.p - scores.actual) ** 2)
