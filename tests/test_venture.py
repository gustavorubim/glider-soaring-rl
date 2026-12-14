"""Separation between planner, controller and privileged evaluator."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import venture_plan as plan
from day_world import identity
from horizon import offers as old_offers
from pilot_inputs import Frame, Instruments, Navigation
from season import table
from venture_report import audit, flights, read, selection
from venture_score import BUDGET, StudySky, choose, future_cues, jobs, view_for
from venture_train import ARMS, DOC, SEEDS, STEPS, intent


def test_test_dates_disjoint_and_availability():
    test = set(plan.dates("test"))
    assert len(test) == 60 and test.isdisjoint(set(table()) | set(old_offers()))
    for d, r in plan.inventory().items():
        deadline = r["13"]["issue"] + 14400
        assert r["13"]["receipt"] <= deadline and r["extra"]["receipt"] <= deadline
        if r["coverage"]:
            assert r["satellite"]["end"] <= r["satellite"]["receipt"] <= deadline
        else:
            assert (plan.load_grid("cloud")[d] < 0).all()
            assert not np.any(plan.extras(d)[1][0])
    assert len(plan.dates("train")) == 35 and len(plan.dates("validation")) == 7


def test_planner_without_truth(monkeypatch):
    load = plan.load_grid

    def guarded(k):
        assert k != "verification"
        return load(k)

    monkeypatch.setattr(plan, "load_grid", guarded)
    model = json.loads((DOC / "model.json").read_text())
    for row in json.loads((DOC / "schedule.json").read_text()):
        if row["launch"]:
            for m in ("v1", "v2"):
                candidates = list(plan.scenarios(row["day"], model, m))
                assert all(0 <= c["reserve_p"] <= c["finish_p"] <= 1 for c in candidates)
                assert row[m] == max(candidates, key=lambda c: (c["score"], -c["km"]))["km"]


def test_forecast_fit_excludes_test_and_confirm(monkeypatch):
    truth = plan.truth
    seen = set()

    def guarded(d):
        seen.add(d)
        return truth(d)

    monkeypatch.setattr(plan, "truth", guarded)
    model = plan.learn()
    assert seen == set(plan.dates("train") + plan.dates("validation"))
    frozen = json.loads((DOC / "model.json").read_text())
    for mode in plan.MODES:
        for key in ("coeff", "radius"):
            np.testing.assert_allclose(model[key][mode], frozen[key][mode], atol=1e-6)


def test_route_options_do_not_rewrite_instruments_or_task():
    a = Instruments(*range(15))
    n = Navigation(1, 5000, 50000, 60000, True, 12000, 150, (), 3000)
    frame = Frame(a, n, (0.3, 0.7))
    assert intent(frame, [0, 0, 0]) == frame
    f = intent(frame, [1, 1, 1])
    assert f.panel is a and f.nav.bearing == pytest.approx(1.32)
    assert f.nav.remaining == n.remaining and f.clouds == pytest.approx((0.495, 1.155))
    assert frame.nav.bearing == 1
    before = replace(frame, nav=replace(n, started=False))
    assert intent(before, [1, 0, 0]).nav == before.nav


def test_privileged_lookahead_is_read_only():
    d = plan.dates("train")[0]
    p = plan.offer(d)
    env = StudySky(p, 427000001, "decay")
    env.reset(seed=427000001)
    before = identity(env)
    cues = future_cues(env, 90)
    assert identity(env) == before and env.time == 0
    env._age_thermals(90)
    profile = np.clip((1 - env.state.alt / env.thermals._thermal_top_alt) / 0.6, 0, 1)
    np.testing.assert_allclose(cues.s, env.thermals._thermal_strength * profile)
    env.close()


def test_neutral_strategic_intent_matches_motor_and_holds_between_decisions():
    args = (plan.dates("train")[0], 427000002, "normal", 60)
    manager = view_for(*args, "strategic", "residual", "manager")
    motor = view_for(*args, "recurrent", "residual", "lstm")
    try:
        a, _ = manager.reset(seed=args[1])
        b, _ = motor.reset(seed=args[1])
        np.testing.assert_allclose(a, b)
        for i in range(32):
            # A request between boundaries must have no effect.
            a = manager.step(np.ones(3) if i else np.zeros(3))[0]
            b = motor.step(np.zeros(2))[0]
            np.testing.assert_allclose(a, b, atol=1e-6)
        manager.step(np.ones(3))
        np.testing.assert_array_equal(manager.choice, np.ones(3))
    finally:
        manager.close()
        motor.close()


def test_two_draws_share_every_declaration():
    tasks = list(jobs("baselines"))
    assert len(tasks) == 41 * 2 * 3
    assert len(list(jobs("fading_refs"))) == 11 * 2 * 2 * 3
    assert all(j[5] != "oracle" for j in jobs("validation"))
    assert {j[2] for j in tasks}.isdisjoint(j[2] for j in jobs("validation"))


def test_snapshot_selection_and_identity():
    snapshots = json.loads((DOC / "training.json").read_text())["runs"]
    assert len(snapshots) == 24
    assert {(r["name"], r["train_seed"], r["budget"]) for r in snapshots} == {
        (a, s, b) for a in ARMS for s in SEEDS for b in STEPS
    }
    assert choose(read("validation")) == selection()
    for r in snapshots:
        assert r["seconds"] <= r["budget"] and r["updates"] > 0


def test_published_scorecard():
    audit()
    df = flights("primary")
    assert set(df.name) == {
        "autonomous",
        "cockpit",
        "oracle",
        "strategic",
        "one",
        "recurrent",
        "terminal",
    }
    assert (df[df.name == "one"].budget == BUDGET).all()
    assert (df[df.name == "terminal"].budget == 4 * BUDGET).all()
    assert df.groupby(["seed", "name"]).size().unstack().notna().all().all()
    for row in read("paired").itertuples():
        assert row.starts == row.landouts + row.timeouts + row.finishes
        assert row.reserve_finishes <= row.finishes
    assert set(read("gates").name) == set(ARMS)


def test_offline_replay_matches_printed_tracks():
    html = (DOC / "replay.html").read_text(encoding="utf8")
    cases, _ = json.JSONDecoder().raw_decode(html.split("const casesData=", 1)[1])
    assert len(cases) == 4 and cases[2]["seed"] == cases[3]["seed"]
    assert [c["km"] for c in cases] == [60, 60, 60, 40]
    sources = {a["source"] for c in cases for a in c["arms"]}
    examples = json.loads((DOC / "examples.json").read_text())
    assert len(examples) == 16 and all(r["sha256"] in sources for r in examples)
    for c in cases:
        assert all(0 < a["end"] - (len(a["t"]) - 1) * 5 <= 5 for a in c["arms"])
