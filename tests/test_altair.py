"""Causal observations, matched initialization and physical comparisons."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from altair_planning_report import results
from altair_preflight import schedule, select
from altair_report import audit, differences, flights, gates, summary
from altair_score import REFS, STAGES, TESTS, disturb, jobs, perturbation, read
from altair_train import (
    ARMS,
    BUDGET,
    DOC,
    SEEDS,
    WIDTHS,
    Channels,
    Direct,
    Practice,
    polar_frame,
    regional,
    space,
    warm_start,
)
from day_world import parent
from pilot_inputs import Frame, Instruments, Navigation
from stable_baselines3.common.policies import ActorCriticPolicy
from venture_plan import dates

from soaring_rl.envs.glider_dynamics import GliderDynamics


def frame(t, netto):
    a = Instruments(t, 22 * t, 0, 1100, 27, 0, 0, 0, 0, 27, 0.4, netto, 1, 0, t)
    n = Navigation(0, 10000, 50000, 60000, True, 13000, 150, ((20000, 0),), 3000)
    return Frame(a, n, tuple([0.33] * 49))


def test_netto_is_replaced_before_all_instrument_history():
    nominal = GliderDynamics()
    f = frame(0, 30)
    g = polar_frame(f, nominal)
    assert f.panel.netto == 30 and g.panel.netto == pytest.approx(
        0.4 + nominal.get_sink_rate(27, 0, 1100)
    )
    left, right = [Channels("integrated", np.zeros(7)) for _ in range(2)]
    for panel in (left, right):
        panel.extra.rng = np.random.default_rng(459000001)
        panel.reset()
    for t in range(200):
        a = left.observe(frame(t, -13))
        b = right.observe(frame(t, 17))
        np.testing.assert_array_equal(a, b)
        assert a[6] == pytest.approx(g.panel.netto / 3)
    assert np.any(a[63:-7]) and len(a) == 114


def test_same_initial_actions_across_input_widths():
    for name in ("basic", "integrated"):
        agent = ActorCriticPolicy(
            space(name),
            parent().action_space,
            lambda _: 1e-5,
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
        )
        warm_start(agent, parent().policy)
        assert agent.observation_space.shape == (912 if name == "integrated" else 704,)


def test_same_rollouts_before_optimizer():
    envs = [Practice(n, 459000002, 0) for n in ("basic", "instruments", "polar", "integrated")]
    for _ in range(5):
        obs = [e.reset()[0] for e in envs]
        for j in range(6):
            for env, y in zip(envs, obs, strict=True):
                assert y.shape == env.observation_space.shape and np.isfinite(y).all()
            a, b, c, d = [x.reshape(8, -1)[:, :63] for x in obs]
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(c, d)
            np.testing.assert_array_equal(np.delete(a, 6, axis=1), np.delete(c, 6, axis=1))
            obs = [e.step(np.zeros(2, np.float32))[0] for e in envs]
    for env in envs:
        env.close()


def test_interventions_repeat_without_changing_course():
    day = dates("train")[0]
    seed = 459000003
    ref = None
    for mode in ("primary", *TESTS):
        world, ctx = regional(day, seed, 60, "normal")
        env = Direct(world, "integrated", ctx)
        disturb(env, seed, mode)
        x, _ = env.reset(seed=seed)
        course = [(p.x, p.y, p.radius) for p in world.task.waypoints]
        if ref is None:
            ref = course
        assert ref == course
        for _ in range(10):
            x = env.step(np.zeros(2))[0]
        assert np.isfinite(x).all()
        if mode in ("delay", "joint"):
            assert env.env.frame.panel.sample_tick == 10 - perturbation(seed)["delay"]
        if mode in ("drag", "joint"):
            assert world.glider.CD0 == pytest.approx(
                GliderDynamics.CD0 * perturbation(seed)["drag"]
            )
        env.close()


def test_pair_counts_and_development_separation():
    samples = json.loads((DOC / "samples.json").read_text())["blocks"]
    assert sum(r["count"] for r in samples) == 65536
    assert all(d.startswith("2023") for b in samples for d in b["days"])
    assert [len(list(jobs(k))) for k in STAGES] == [536, 2814, 1386]
    assert not {j[2] for j in jobs("direct")}.intersection(SEEDS)


def test_frozen_training_runs():
    runs = json.loads((DOC / "training.json").read_text())["runs"]
    assert len(runs) == 21 and {(r["name"], r["train_seed"]) for r in runs} == {
        (n, s) for n in ARMS for s in SEEDS
    }
    for r in runs:
        assert (
            r["steps"] == BUDGET
            and r["updates"] == 192
            and r["width"] == WIDTHS.get(r["name"], 256)
        )
        assert r["inputs"] == space(r["name"]).shape[0]
        assert sum(r["starts"].values()) == r["episodes"] + 4


def test_report_counts_and_decisions():
    audit()
    df = flights()
    totals = summary(df)
    assert (totals.starts == totals.finishes + totals.landouts + totals.timeouts).all()
    assert (totals.reserve_finishes <= totals.finishes).all()
    means = totals.drop(columns="train_seed").groupby(["panel", "name"]).mean()
    pd.testing.assert_frame_equal(
        gates(means, differences(df[df.panel == "primary"])), read("gates")
    )
    effects = read("effects")
    assert (effects.gained - effects.lost == effects.observed - effects.control).all()


def test_replay_metadata_and_scored_endpoints():
    html = (DOC / "replay.html").read_text(encoding="utf8")
    data, _ = json.JSONDecoder().raw_decode(html.split("const casesData=", 1)[1])
    assert len(data) == 4 and "privileged" not in html
    for clip in data:
        assert {a["name"] for a in clip["arms"]} == set((*REFS, *ARMS))
        assert sum(a["visible"] for a in clip["arms"]) == 3
        assert all(0 < a["end"] - 5 * (len(a["t"]) - 1) <= 5 for a in clip["arms"])


def test_no_forced_start_or_pilot_specific_course():
    options = pd.DataFrame(
        [
            (n, km, 0.50, 0.35, expected)
            for n, values in (("autonomous", (28, 44)), ("cockpit", (28, 28)))
            for km, expected in zip((40, 60), values, strict=True)
        ],
        columns=["name", "km", "lower_finish", "lower_reserve", "expected"],
    )
    assert select(options) == 40
    options.loc[2, "lower_reserve"] = 0.349
    assert select(options) == 60
    options.loc[1, "lower_finish"] = 0.49
    assert select(options) == 0


def test_forecast_comparison_keeps_declines_in_denominator():
    assert schedule().km.value_counts().to_dict() == {0: 36, 40: 10, 60: 11, 80: 3}
    scores = results()
    pd.testing.assert_frame_equal(scores, read("planning"))
    assert scores.groupby("panel").size().eq(29).all()
    np.testing.assert_allclose(scores.km_per_offer * 60 * 2, scores.credit)
    assert scores[scores.panel == "sized"].starts.eq(48).all()
