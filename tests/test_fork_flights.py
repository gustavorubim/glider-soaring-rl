"""Matched thermal decisions, teacher leakage and autonomous qualification."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from fork_eval import MODELS
from fork_flights import (
    PARENT,
    Alternative,
    advance,
    branch,
    clock_hash,
    courses,
    eligible,
    make_vec,
    point,
    utility,
)
from fork_train import SEEDS, choose, crossfit, features, folds


def test_forks_do_not_share_launch_ids():
    seen = set(SEEDS)
    for stage, count in zip(
        ("teach", "probe", "validation", "test"), (144, 48, 36, 120), strict=True
    ):
        cases = courses(stage)
        ids = {c[3] for c in cases}
        assert len(ids) == len(cases) == count and not ids & seen
        assert len({c[:2] for c in cases}) == 12
        seen.update(ids)
    assert len(MODELS) == 13


def test_preference_threshold_and_folds():
    assert choose(np.array([[0, 0.4, 0.1], [2, 2, 2.5], [-3, -1, -2]])).tolist() == [0, 2, 1]
    groups = np.repeat(np.arange(15), 2)
    f = folds(groups, SEEDS[0])
    assert len(set(f)) == 5 and np.array_equal(f[::2], f[1::2])
    rng = np.random.default_rng(111)
    x = rng.normal(size=(len(f), 704)).astype(np.float32)
    y = rng.normal(size=(len(f), 5))
    original = crossfit(groups, x, y, SEEDS[0])
    y[f == 0, 1:] += 10
    changed = crossfit(groups, x, y, SEEDS[0])
    np.testing.assert_array_equal(original[f == 0], changed[f == 0])
    assert not np.array_equal(original[f != 0], changed[f != 0])
    xx = x.copy()
    xx.reshape(-1, 8, 88)[:, :, 63:] = 5
    np.testing.assert_array_equal(features(x), features(xx))


def test_utility_capped_credit_reserve_and_outcome():
    z = np.array([[0, 0, 900, 24, 0, 10000, 0], [0, 0, 900, 24, 0, 9000, 0]], float)
    assert utility(z, "flying", 120) == pytest.approx(0.15)
    z[-1, 2] += 500
    assert utility(z, "flying", 120) == pytest.approx(0.15)
    z = np.insert(z, 1, z[0], axis=0)
    z[1, 2] = 299
    assert utility(z, "flying", 120) == pytest.approx(0.15 - 4)
    assert utility(z, "finished", 120) == pytest.approx(0.15 - 4 + 30 + 118 * 0.025)
    assert utility(z, "landed_out", 120) == pytest.approx(0.15 - 4 - 30)


def test_probe_commands_end_and_use_turn_direction():
    a = SimpleNamespace(
        tick=99, bank=-0.5, altitude=820, gross=0.5, yaw_rate=-0.25, wind_e=0, wind_n=0, heading=0
    )
    n = SimpleNamespace(bearing=0, distance=4000, deadline=1200, started=True)
    frame = SimpleNamespace(panel=a, nav=n)
    assert eligible([a] * 30, frame)
    assert not eligible([a] * 29, frame)
    for name, hold in (
        ("leave", 0),
        ("one", math.ceil(math.tau / 0.25)),
        ("two", math.ceil(math.tau * 2 / 0.25)),
        ("height", 90),
    ):
        policy = Alternative(name, a)
        for _ in range(hold):
            assert policy.command(frame)[0] < 0
        for _ in range(40):
            assert policy.command(frame)[0] == 0
        assert policy.command(frame) is None and policy.exit == hold
    policy = Alternative("height", a)
    a.altitude += 81
    assert policy.command(frame)[0] == 0
    assert Alternative("normal", a).command(frame) is None


def test_replayed_parent_does_not_advance_source(monkeypatch):
    import fork_flights as ff

    # Shorten the horizon for this state-cloning regression.
    monkeypatch.setattr(ff, "HORIZONS", (5, 10))
    panel, _, level, seed, _ = courses("teach")[0]
    vec = make_vec(PARENT["settings"], level, panel)
    try:
        vec.seed(seed)
        obs = vec.reset()
        env = vec.venv.venv.envs[0]
        initial = clock_hash(env)
        _, x, actions, path, hashes = branch((env, obs), "normal", False)
        assert clock_hash(env) == initial and point(env) == tuple(path[0])
        assert np.array_equal(obs[0], x[0]) and len(actions) == 4
        for i in range(1, 11):
            advance(env, obs, ff.parent().predict(obs, deterministic=True)[0][0])
            assert point(env) == tuple(path[i])
            if i in hashes:
                assert hashes[i] == clock_hash(env)
    finally:
        vec.close()


def test_seed_indexing_preserves_matched_controls():
    import pandas as pd
    from fork_report import compare_flights

    rows = []
    for arm, seed in MODELS:
        for i in range(4):
            both = int(arm == "baseline" or seed != SEEDS[0] or i > 1)
            rows.append(
                dict(
                    arm=arm,
                    train_seed=seed,
                    panel="changing",
                    seed=i,
                    condition="wind",
                    fingerprint=str(i),
                    finish=both,
                    safe=both,
                    score_time=1 - both / 2,
                    seconds=180 if arm == "long" else 120,
                    circle_s=10,
                    weak_high_s=10,
                    low_s=0,
                    prompt=1,
                    eligible=2,
                    recovered=1,
                    dipped=1,
                )
            )
    df = pd.DataFrame(rows).sample(frac=1, random_state=7)
    result = compare_flights(df, "all", draws=100)
    assert len(result) == 7
    assert set(df.train_seed) == {0, *SEEDS}
    long = [p for p in result if p["arm"] == "long"]
    baseline, practice = long
    assert baseline["pairs"] == practice["pairs"] == 12 and baseline["shared"] == 10
    assert baseline["finish_pp"] == pytest.approx(-100 / 6)
    assert practice["finish_pp_lo"] == practice["finish_pp_hi"] == 0
    assert practice["time_ratio"] == 1.5
