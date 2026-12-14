"""Reward boundaries, causal training, episode sampling and paired analysis."""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from reserve_eval import MODELS, diagnose, launches, signals
from reserve_followup import cases
from reserve_report import compare, weights
from reserve_train import (
    ENVS,
    STEPS,
    TrainingFlight,
    phase_index,
    reserve_value,
    training_env,
    weak_cost,
)
from thermal_eval import ALT, BANK, REMAIN, TAS, YAW


def test_training_phase_and_seeds():
    assert [
        phase_index(i) for i in [0, STEPS // ENVS // 3, STEPS // ENVS // 3 + 1, STEPS // ENVS - 1]
    ] == [0, 0, 1, 2]
    valid, test = ({c[3] for c in launches(stage)} for stage in ("validation", "test"))
    assert len(valid) == 36 and len(test) == 120 and valid.isdisjoint(test)
    assert len(MODELS) == 19
    fresh = {c[3] for c in cases()}
    assert len(fresh) == 120 and fresh.isdisjoint(valid | test)


def test_reward_coefficients():
    assert weak_cost(900, 0.5, 5, 0) == pytest.approx(0.12)
    assert weak_cost(725, -0.5, -5, 0) == pytest.approx(0.06)
    assert weak_cost(550, 0.5, 6, -30) == 0
    assert weak_cost(900, 0.1, 5, 0) == weak_cost(900, 0.5, 4, 0) == weak_cost(900, 0.5, 6, 17) == 0
    assert reserve_value(701) == reserve_value(900) == 0
    assert reserve_value(150) == -80
    assert reserve_value(300) < reserve_value(600) < 0


class ScriptedFlight(gym.Env):
    def reset(self, **kwargs):
        self.state = SimpleNamespace(alt=800.0, airspeed=25.0, bank=0.7, yaw_rate=0.25)
        self.task_meta = {}
        self.received = []
        return "cockpit", {}

    def step(self, cmd):
        self.received.append(cmd)
        self.state.alt = cmd
        return "cockpit", 1.0, False, False, {}


def test_cost_only_on_first_breach_and_no_override():
    env = TrainingFlight(ScriptedFlight(), "reserve")
    for _ in range(2):
        env.reset()
        altitudes = [300.0, 290.0, 310.0, 250.0, 800.0]
        results = [env.step(h) for h in altitudes]
        assert env.unwrapped.received == altitudes and all(r[0] == "cockpit" for r in results)
        assert sum(r[1] for r in results) == pytest.approx(5 - 12)


def test_weak_history_needs_30_steps_and_resets():
    env = TrainingFlight(ScriptedFlight(), "weak")
    for _ in range(2):
        env.reset()
        assert all(env.step(800.0)[1] == 1.0 for _ in range(29))
        assert env.step(800.0)[1] < 1.0


def test_staged_and_joint_have_identical_inputs_and_dynamics():
    a = training_env("staged")
    b = training_env("joint")
    try:
        for vec in (a, b):
            vec.seed(171810000)
        np.testing.assert_array_equal(a.reset(), b.reset())
        for _ in range(35):
            cmd = np.tile([0.6, 0.0], (ENVS, 1))
            np.testing.assert_array_equal(a.step(cmd)[0], b.step(cmd)[0])
        for env in b.venv.venv.envs:
            assert env.phase == "1"
            env.steps = STEPS // ENVS - 1
        b.reset()
        assert all(env.phase == "3" for env in b.venv.venv.envs)
    finally:
        a.close()
        b.close()


def test_signal_uses_energy_and_independent_exposure():
    z = np.zeros((191, 9))
    z[:, TAS] = 25
    z[:, ALT] = 1000.0
    z[1:51, BANK] = 0.55
    z[1:51, YAW] = math.pi / 14
    z[:, REMAIN] = 10000 - 18 * np.arange(len(z))
    assert np.flatnonzero(signals(z)).tolist() == list(range(30, 51))
    d = diagnose(z)
    assert d["weak_high_s"] == 21 and d["eligible"] == d["prompt"] == 1
    assert d["observed"] == 1 and d["progress_m"] == 2160
    z[30:, TAS] = 32
    assert not signals(z)[30]
    z[:, ALT] = 530
    z[-1, ALT] = 700
    assert diagnose(z)["weak_high_s"] == 0 and diagnose(z)["recovered"] == 1


def test_clustered_pairs():
    rows = []
    for arm, s in MODELS:
        for i in range(4):
            finish = int(arm != "joint" or i % 2 == 0)
            rows.append(
                dict(
                    arm=arm,
                    train_seed=s,
                    panel="shifted",
                    condition=str(i % 2),
                    seed=i,
                    fingerprint=str(i),
                    finish=finish,
                    safe=finish,
                    seconds=120 if arm == "joint" else 60,
                    score_time=1 - finish / 2,
                    circle_s=15,
                    weak_high_s=10,
                    low_s=0,
                    prompt=1,
                    eligible=2,
                    recovered=0,
                    dipped=1,
                )
            )
    df = pd.DataFrame(rows).sample(frac=1, random_state=8)
    assert (weights(df[df.arm == "baseline"], 50).sum(axis=1) == 12).all()
    x = next(
        r
        for r in compare(df, "all", draws=50)
        if r["arm"] == "joint" and r["reference"] == "baseline"
    )
    assert x["shared"] == 6 and x["pairs"] == 12
    assert x["finish_pp"] == x["finish_pp_lo"] == x["finish_pp_hi"] == -50
    assert x["time_ratio"] == 2 and x["high_weak_s_h"] == pytest.approx(-300)
    extra = compare(df[df.arm.isin(["baseline", "joint"])], "all", draws=50, arms=("joint",))
    assert extra == [x]
