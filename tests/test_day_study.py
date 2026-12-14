"""Guard the simulator boundary, assignment, replay, and independent comparisons."""

import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from day_eval import jobs
from day_extensions import Evolving, divert
from day_plan import declare, fit
from day_train import METHODS, SEEDS, Balanced, context, control, event, period
from day_world import Day, Motor, PilotPanel, archive, forecast, identity, offers, study


def test_splits_and_design():
    groups = list(archive().values())
    assert list(map(len, groups)) == [7, 1, 2]
    assert len(set.union(*(set(g) for g in groups))) == 10
    ids = set()
    for split in archive():
        current = {c[2] for c in offers(split)}
        assert not current.intersection(ids)
        assert all(not any(s <= j < s + 100000 for s in SEEDS) for j in current)
        ids.update(current)
    cases = list(jobs("test"))
    assert len(set(cases)) == 48 * len(SEEDS) * len(METHODS) == len(cases)
    assert all(c[0] == "test" and c[3] == 18 for c, _, _ in cases)


def test_planner_boundary():
    choices = list(offers("test"))[:4]
    with pytest.raises(ValueError):
        fit(choices, [1, 1, 1, 1])
    np.testing.assert_array_equal(forecast(choices[0]), forecast(choices[1]))
    np.testing.assert_array_equal(context(choices[0])[:5], context(choices[1])[:5])
    assert declare(choices, np.zeros(8), 0.75) == (None, None)
    assert declare(choices, np.zeros(8), 0)[1] == choices[0]


def test_isolated_run_copies_only_public_inputs(tmp_path, monkeypatch):
    import day_eval

    output = tmp_path / "trial"
    monkeypatch.setattr(day_eval, "OUT", output)
    monkeypatch.setattr(day_eval, "REPORT", output / "report")

    day_eval.prepare("controls")
    assert {p.name for p in (output / "report").iterdir()} == {"forecast.csv", "afternoon.csv"}


@pytest.mark.parametrize("i", [0, 4, 8])
def test_same_air_and_position(i):
    a, b = list(offers("test"))[i : i + 2]
    long, short = Day(a), Day(b)
    for env in (long, short):
        env.reset(seed=a[2])
        assert env.task.total_distance / 1000 == pytest.approx(env.case[-1])
        assert env.min_altitude == 150
        assert env.max_time == 10800
    assert identity(long) == identity(short)
    for _ in range(10):
        for e in (long, short):
            e.step(np.zeros(2))
        assert long.state.alt == short.state.alt
        assert long.state.x == short.state.x


def test_integral_and_diurnal():
    case = next(offers("development"))
    e, w, d = Day(case), Day(case, "spread"), Evolving(case, "diurnal")
    for env in (e, w, d):
        env.reset(seed=case[2])
        env._age_thermals(7200)
    np.testing.assert_allclose(w.thermals.mean_profile, e.thermals.mean_profile)
    np.testing.assert_allclose(e.thermals._thermal_radius * 1.3, w.thermals._thermal_radius)
    assert not np.allclose(e.thermals.mean_profile, d.thermals.mean_profile)


@torch.inference_mode()
def test_frozen_stack_matches_direct_panel():
    case = next(offers("development"))
    panel = PilotPanel(Day(case), groups=())
    obs, _ = panel.reset(seed=case[2])
    motor = Motor()
    x = np.zeros_like(motor.x)
    for _ in range(11):
        x[:, :-88] = x[:, 88:].copy()
        x[:, -88:] = obs
        u = motor.read(panel.frame)
        np.testing.assert_array_equal(motor.x, x)
        np.testing.assert_array_equal(u, motor.net.predict(x, deterministic=True)[0][0])
        for arm in METHODS:
            np.testing.assert_array_equal(control(arm, u, np.zeros(2)), u)
        obs, *_ = panel.step(u)
    assert period("manager") == 8 * period("ppo")


def test_balanced_ring_buffer():
    box = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    buf = Balanced(100, box, box, device="cpu")
    for j in range(104):
        x = np.zeros((1, 2))
        buf.add(x, x, x, np.zeros(1), np.zeros(1), [{"event": j % 4 if j < 7 else 0}])
    assert buf.size() == 100 and np.count_nonzero(buf.labels) == 2
    assert buf.sample(100).actions.shape == (100, 2)
    assert (
        buf.draws.sum() == 100 and buf.draws[1] >= 25 and buf.draws[2] >= 25 and buf.draws[3] == 0
    )
    a = SimpleNamespace(altitude=500, bank=0.5)
    assert [
        event(a, SimpleNamespace(altitude=z, bank=b))
        for z, b in [(520, 0.5), (390, 0), (450, 0.5), (520, 0)]
    ] == list(range(4))


@pytest.mark.parametrize("j", range(4))
def test_diversion_preserves_physics_and_clock(j):
    case = list(offers("development"))[4 * j]
    e = Day(case)
    audit = study.AuditedFlight(PilotPanel(e, groups=()), zero_reward=True)
    audit.reset(seed=case[2])
    audit.step(np.zeros(2))
    before = identity(e)
    assert divert(audit, "home") == "home"
    assert identity(e) == before and e.time == 1 and e.task.started
    _, _, done, _, info = audit.step(np.zeros(2))
    assert done == (np.hypot(e.state.x, e.state.y) <= 500)
    assert e.time == 2 and audit.steps == 2
    if done:
        assert info["audit"]["outcome"] == "finished"
