"""Check pilot-only prospect calculations and separation of fitting and flight scoring."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import stride_plan as plan
from pilot_inputs import Frame, Instruments, Navigation
from stride_report import audit, flights, gates, intervals, summary
from stride_score import DOC, NAMES, STAGES, jobs, read
from stride_train import ARMS, BUDGET, SEEDS, Transfer, prospects, source


def frame(column=3):
    a = Instruments(0, 0, 0, 1100, 27, 0, 0, 0, 0, 27, 0, 0, 0, 0, 0)
    n = Navigation(0, 20000, 50000, 60000, True, 12000, 150, (), 3000)
    cells = [0.0] * 49
    cells[3 * 7 + column] = 0.8
    return Frame(a, n, tuple(cells))


def test_prospect_geometry_and_missing_cues():
    a, b = map(prospects, [frame(1), frame(5)])
    np.testing.assert_allclose(a[:4], b[-4:])
    assert a[1] > 0 and b[-3] > 0 and not a[4:].any()
    straight = frame()
    assert prospects(straight)[4] > a[0]
    assert not prospects(replace(straight, clouds=())).any()
    assert not prospects(replace(straight, panel=replace(straight.panel, altitude=151))).any()


def test_time_to_intercept_and_arrival_margin_respond_to_wind():
    f = frame()
    left = prospects(replace(f, panel=replace(f.panel, wind_n=-7)))
    right = prospects(replace(f, panel=replace(f.panel, wind_n=7)))
    assert left[5] > right[5] and left[6] < right[6] and left[7] < right[7]


def test_matched_curriculum_and_policy_inputs():
    for s in SEEDS:
        for i in range(0, 100, 10):
            block = [source("mixed", s, j) for j in range(i, i + 10)]
            assert block == [source("combined", s, j) for j in range(i, i + 10)]
            assert [block.count(k) for k in ("season", "regional", "legacy")] == [4, 3, 3]
            assert source("predictive", s, i) == "season"
    main, extra = [Transfer(440000001, n) for n in ("mixed", "combined")]
    for i in range(10):
        a, _ = main.reset()
        b, _ = extra.reset()
        assert b.shape == extra.observation_space.shape and len(b) == len(a) + 12
        np.testing.assert_allclose(a, b[:-12])
        np.testing.assert_allclose(prospects(extra.plane.env.frame), b[-12:])
        neutral = np.zeros(3, np.float32)
        a = main.step(neutral)[0]
        b = extra.step(neutral)[0]
        np.testing.assert_allclose(a, b[:-12])
    main.close()
    extra.close()


def test_seeds_and_job_pairing():
    stages = [list(jobs(k)) for k in STAGES[:-1]]
    calibration = stages[0] + stages[2]
    assert len(calibration) == 35 * 3 * len(NAMES)
    assert all(j[1].startswith("2023") for j in calibration)
    tests = stages[1] + stages[3]
    assert not {j[2] for j in calibration}.intersection(j[2] for j in tests)
    assert len(tests) == (82 + 22 + 6 + 24) * (2 + 4 * 3)
    for j in tests:
        assert j[4] == (0 if j[0] == "legacy" else 60)


def test_shortest_fallback_and_best_eligible():
    x = pd.DataFrame(dict(km=[40, 60, 80], qualifies=[0, 0, 0], expected=[23, 29, 32]))
    assert plan.select(x).km == 40
    x["qualifies"] = [1, 1, 0]
    assert plan.select(x).km == 60
    x["expected"] = [25, 25, 50]
    assert plan.select(x).km == 40


def test_declarations_without_later_grid(monkeypatch):
    import venture_plan

    original = venture_plan.load_grid

    def guard(name):
        assert name != "verification"
        return original(name)

    plan.forecast.cache_clear()
    plan.inputs.cache_clear()
    monkeypatch.setattr(plan, "load_grid", guard)
    monkeypatch.setattr(venture_plan, "load_grid", guard)
    model = json.loads((DOC / "planner.json").read_text())
    choices, selected = plan.plan(model)
    assert (choices.p_reserve <= choices.p_finish).all()
    expected = read("declarations")
    assert len(selected) == 41 * len(NAMES)
    assert selected.km.tolist() == expected.km.tolist()
    assert selected[selected.qualifies == 0].km.eq(40).all()
    x = selected[selected.qualifies == 1]
    assert (x.lower_reserve >= 0.35).all() and (x.lower_finish >= 0.5).all()
    assert np.isfinite(choices.expected).all()


def test_all_snapshots_and_pairing():
    rows = json.loads((DOC / "training.json").read_text())["runs"]
    assert {(r["name"], r["train_seed"]) for r in rows} == {
        (n, s) for n in ("strategic", *ARMS) for s in SEEDS
    }
    assert all(r["seconds"] <= BUDGET and r["updates"] == 256 for r in rows)
    assert audit() == sum(len(read(k)) for k in STAGES)
    df = flights()
    counts = summary(df)
    assert (counts.starts == counts.finishes + counts.landouts + counts.timeouts).all()
    assert (counts.reserve_finishes <= counts.finishes).all()
    means = counts.drop(columns="train_seed").groupby(["panel", "name"]).mean()
    result = gates(means, intervals(df[df.panel == "primary"]))
    pd.testing.assert_frame_equal(result, read("gates"))


def test_distance_credit_and_replay():
    table = read("planners")
    for r in table.itertuples():
        if r.planner == "fixed":
            assert r.km_per_offer == pytest.approx(41 * r.completion)
    html = (DOC / "replay.html").read_text(encoding="utf8")
    clips, _ = json.JSONDecoder().raw_decode(html.split("const casesData=", 1)[1])
    assert len(clips) == 4 and "privileged" not in html
    for clip in clips:
        assert {a["name"] for a in clip["arms"]} == set(NAMES)
        assert all(0 < a["end"] - 5 * (len(a["t"]) - 1) <= 5 for a in clip["arms"])


def test_pilot_masks_and_reconstructed_netto():
    from stride_probe import mask
    from stride_report import sensitivity
    from stride_vario import reading

    from soaring_rl.envs.glider_dynamics import GliderDynamics

    sample = np.arange(704, dtype=np.float32)
    assert not mask(sample, "no_clouds", 50).reshape(8, 88)[:, 14:63].any()
    assert not mask(sample, "no_varios", 50).reshape(8, 88)[:, 5:7].any()
    assert np.all(mask(sample, "last_only", 40).reshape(8, 88) == sample[-88:])
    assert sample[-86] == 618
    a = frame().panel
    nominal = GliderDynamics()
    assert reading("polar_netto", a, nominal) == reading(
        "polar_netto", replace(a, netto=99), nominal
    )
    df = sensitivity()
    assert len(df) == 7 and (df.starts == 82).all()
    assert (df.starts == df.finishes + df.landouts + df.timeouts).all()
