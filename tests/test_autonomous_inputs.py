"""Feature isolation, timing, geometry and actuator ownership for autonomous PPO."""

import sys
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from autonomous import make_vec, spec
from pilot_inputs import BASE, GROUPS, Frame, Instruments, Navigation, Pipeline
from pilot_panel import PilotPanel, declared_polar


def frame(t=0, **values):
    a = Instruments(t, 5.0, 2.0, 1000.0, 24.0, 0.0, 0.0, 0.0, 0.0, 24.0, 1.0, 1.0, 0.0, 0.0, t)
    n = Navigation(0.0, 2400.0, 4600.0, 5000.0, True, 5000.0, 150.0, ((2400.0, np.pi / 2),), 400.0)
    return Frame(replace(a, **values), n)


def test_units_geometry_and_speed_are_observations():
    p = Pipeline(((24.0, 1.0), (34.0, 1.1)), GROUPS)
    x = p.observe(frame())
    assert len(x) == 88 and len(BASE) == 63
    d = dict(zip(p.names, x, strict=True))
    assert d["wp_margin"] == pytest.approx(0.6)
    assert d["finish_margin"] == pytest.approx(0.6 - 2 / 24)
    assert d["outbound_sin"] == pytest.approx(1.0)
    assert d["mc_tas"] == 1 and d["mc_feasible"] == 1
    d = dict(zip(p.names, p.observe(frame(1, wind_e=40.0)), strict=True))
    assert d["mc_feasible"] == d["glide_feasible"] == 0
    assert d["finish_margin"] == -10


def test_estimator_reset_and_stale_packets():
    p = Pipeline(declared_polar(), GROUPS)
    first = p.observe(frame())
    idx = p.names.index
    x = p.observe(frame(1, netto=3.0))
    stale = p.observe(frame(2, netto=3.0, sample_tick=1))
    assert stale[idx("filtered_netto")] == x[idx("filtered_netto")]
    assert stale[idx("atmo_age")] == pytest.approx(0.1)
    assert stale[idx("atmo_fresh")] == 0
    with pytest.raises(ValueError):
        p.observe(frame(3, sample_tick=4))
    with pytest.raises(ValueError):
        p.observe(frame(3, sample_tick=0))
    assert p.observe(frame(3, netto=2.0))[idx("filtered_netto")] == pytest.approx(2 / 3)
    p.reset()
    np.testing.assert_array_equal(first, p.observe(frame()))


def test_registration_does_not_shift_prior_slots(monkeypatch):
    prior = Pipeline(declared_polar(), GROUPS).observe(frame())

    class Example:
        names = ("example",)

        def read(self, f):
            return (f.panel.gross * 0.5,)

    monkeypatch.setitem(GROUPS, "new", lambda polar: Example())
    p = Pipeline(declared_polar(), GROUPS)
    np.testing.assert_array_equal(np.r_[prior, 0.5], p.observe(frame()))
    off = Pipeline(declared_polar(), ())
    y = off.observe(frame())
    np.testing.assert_array_equal(y[:63], prior[:63])
    assert not y[63:].any()
    assert off.names == p.names
    with pytest.raises(ValueError):
        Pipeline(declared_polar(), ["unknown"])


@pytest.mark.parametrize("training", [True, False])
def test_no_controller_between_network_and_physics(monkeypatch, training):
    cfg = spec("all", 1, 8192, False, True)
    vec = make_vec(cfg, training=training)
    try:
        outer = vec.venv.venv.envs[0]
        panel = outer if training else outer.env
        assert isinstance(panel, PilotPanel) and panel.env is panel.unwrapped
        assert isinstance(panel, gym.ObservationWrapper)
        if training:
            assert len({id(wrapper.pipeline) for wrapper in vec.venv.venv.envs}) == 4
        vec.seed(125110000)
        obs = vec.reset()
        assert obs.shape == (vec.num_envs, 8 * 88)
        assert not obs[:, :-88].any()
        assert not obs[:, -88 + 14 : -88 + 63].any()
        received = []
        step = panel.env.glider.step

        def capture(*args, **kwargs):
            received.append([kwargs["bank_cmd"], kwargs["pitch_cmd"]])
            return step(*args, **kwargs)

        monkeypatch.setattr(panel.env.glider, "step", capture)
        commands = np.random.default_rng(22).uniform(-1, 1, (32, vec.num_envs, 2)).astype("f")
        stamps = []
        for cmd in commands:
            obs, _, done, _ = vec.step(cmd.copy())
            assert not done.any() and np.isfinite(obs).all()
            stamps.append(panel.frame.panel.sample_tick)
        np.testing.assert_array_equal(received, commands[:, 0])
        assert stamps[23:30] == [24] * 6 + [30]
        vec.seed(125110000)
        again = vec.reset()
        assert not again[:, :-88].any()
        assert panel.frame.panel.sample_tick == 0
    finally:
        vec.close()


def test_identical_readings_hide_different_thermal_worlds():
    cfg = spec("all", 1, 8192, True, False)
    vec = make_vec(cfg)
    try:
        panel = vec.venv.venv.envs[0].env

        def sample(move):
            vec.seed(125120000)
            vec.reset()
            env = panel.unwrapped
            env.thermals._thermal_x += move
            env._mean_strength[:] += move
            env.cues.real[:] = bool(move)
            panel.pipeline.reset()
            return panel.observation(np.full(100, move))

        np.testing.assert_array_equal(sample(0), sample(2000))
    finally:
        vec.close()
