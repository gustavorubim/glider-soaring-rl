"""Contracts for simulator-only preflight modeling and recurrent pilots."""

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import horizon
from day_world import identity
from horizon import DOC, Regional, available, center, coords, forecast_context, grids, offers, route
from horizon_archive import dates
from horizon_plan import choose_distance, fit, regional
from horizon_report import gates, paired, read, verify
from horizon_score import ALL, jobs
from horizon_train import ARMS, SEEDS, exposure
from season import plan, table


def test_split_and_causality():
    later = grids("verification")
    earlier = grids("forecast")
    assert len(earlier) == len(later) == len(set(dates())) == 108
    assert set(earlier) == set(later)
    assert len(available("test")) == 42
    for d, (split, p) in offers().items():
        assert p == plan(d, split, center(earlier[d]))
        if split == "test":
            assert d.startswith("2025") and d not in table()
        if split == "train":
            assert d.startswith("2023")
    assert set(read("train").day) == {d for d, _ in available("train")}


def test_no_verification_access_when_planning(monkeypatch):
    model = json.loads((DOC / "model.json").read_text())
    early = grids("forecast")

    def allow_only_forecast(name):
        assert name == "forecast"
        return early

    monkeypatch.setattr(horizon, "grids", allow_only_forecast)
    schedule = json.loads((DOC / "schedule.json").read_text())
    for d, p in available("test"):
        assert choose_distance(p, early[d], model) == schedule[d]
        x = forecast_context(p)
        assert x[2] == pytest.approx(early[d][p.hour - 17, 10, 10, 2] / 2000)
        assert x[5] == pytest.approx(p.km / 60)
        assert schedule[d] <= 38 * (p.close - p.hour)
        assert regional(early[d], model["beta"]).min() >= 0


def test_model_and_probability_constraints():
    m = fit()
    archived = json.loads((DOC / "model.json").read_text())
    for name in ("beta", "complete", "reserve"):
        np.testing.assert_allclose(m[name], archived[name], atol=1e-5)
    df = read("predictions")
    assert df.finish_p.between(0, 1).all()
    assert df.reserve_p.between(0, df.finish_p).all()
    np.testing.assert_allclose(
        df.utility, df.km * df.finish_p - 45 * (1 - df.finish_p) - 20 * (df.finish_p - df.reserve_p)
    )


def test_projected_distance_and_orientation():
    assert coords(0, 0) == (10, 10)
    y, x = coords(18000, -24000)
    assert np.hypot(x - 10, y - 10) == pytest.approx(5)
    for _, p in available("test"):
        a = route(p)
        assert a.shape == (p.points + 2, 2)
        np.testing.assert_allclose(a / p.km, route(replace(p, km=60)) / 60)
        assert np.linalg.norm(np.diff(a, axis=0), axis=1).sum() == pytest.approx(1000 * p.km)


def test_resizing_holds_sky_and_start_fixed():
    _, p = available("train")[0]
    values = []
    for n in [40, 100]:
        e = Regional(replace(p, km=n), 417000001, "normal")
        for _ in range(2):
            e.reset(seed=417000001)
            assert e.task.total_distance == pytest.approx(n * 1000)
            values.append(
                (identity(e), e.max_time, e.state.x, e.state.y, e.state.alt, e.state.heading)
            )
            e.step(np.float32([0.0, 0.0]))
        e.close()
    assert len(set(values)) == 1


def test_unannounced_decay():
    _, p = available("train")[0]
    a, b = [Regional(p, 417000002, c) for c in ("normal", "decay")]
    for e in (a, b):
        e.reset(seed=417000002)
    assert identity(a) == identity(b)
    for t, factor in [(600, 1), (1500, 0.5), (2500, 0.2)]:
        a._age_thermals(t)
        b._age_thermals(t)
        np.testing.assert_allclose(b.thermals.peak, factor * a.thermals.peak)
    a.close()
    b.close()


@pytest.mark.parametrize("seed", SEEDS)
def test_budget_and_exposure(seed):
    for block in range(10):
        assert Counter(exposure(seed, block * 10 + i) for i in range(10)) == {
            None: 6,
            "weaker": 2,
            "decay": 2,
        }
    data = json.loads((DOC / "training.json").read_text())["runs"]
    runs = {r["arm"]: r for r in data if r["seed"] == seed}
    assert set(runs) == set(ARMS)
    for name, r in runs.items():
        assert r["updates"] == (256 if name == "short" else 1024)
        assert r["decisions"] * 4 == (131072 if name == "short" else 524288)
        assert r["seconds"] <= r["decisions"] * 4
        assert sum(r["starts"].values()) == r["episodes"] + 1


def test_results_and_decisions():
    verify()
    assert len(list(jobs("test"))) == len(available("test")) * len(ALL)
    df = read("strategies")
    assert (df.offers == 60).all()
    assert (df.finishes + df.landouts + df.timeouts == 42).all()
    means = read("means").set_index(["panel", "name"])
    expected = gates(means, paired(read("test")))
    assert expected.to_dict("records") == read("gates").to_dict("records")
