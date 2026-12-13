import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import run  # noqa: E402
from overnight.audit import fingerprint  # noqa: E402


def test_training_speed_response_keeps_reference_evaluation_and_sky_fixed():
    cfg = json.loads((ROOT / "models/cloud_map_agent_cap/config.json").read_text())
    cfg.update(level="test:boss", sky_profile="reference", train_energy_exchange=True)
    a = SimpleNamespace(**cfg)
    base = run.make_vec(a, 1, None)
    train = run.make_vec(a, 1, None, training=True)
    challenge = run.make_vec(a, 1, None, energy_exchange=True)
    try:
        for seed in (2101, 2102):
            observations = []
            launches = []
            gains = []
            for vec, coupled in ((base, False), (train, True), (challenge, True)):
                vec.seed(seed)
                observations.append(vec.reset().copy())
                e = vec.get_attr("unwrapped")[0]
                assert e.glider.energy_exchange is coupled
                assert not e.changing_sky
                launches.append(fingerprint(e))
                old = e.state
                vec.step(np.array([[0.0, 1.0]], dtype=np.float32))
                before = np.hypot(old.vx - e.state.wind_x, old.vy - e.state.wind_y)
                gains.append(e.state.airspeed - before)
            assert len(set(launches)) == 1
            np.testing.assert_array_equal(observations[0], observations[1])
            np.testing.assert_array_equal(observations[0], observations[2])
            np.testing.assert_allclose(gains, [2.0, 0.8, 0.8], atol=1e-7)
    finally:
        for v in (base, train, challenge):
            v.close()


def test_speed_response_can_be_crossed_with_each_vertical_update():
    cfg = json.loads((ROOT / "models/cloud_map_agent_cap/config.json").read_text())
    cfg.update(level="test:boss", sky_profile="reference")
    a = SimpleNamespace(**cfg)
    for coupled, accel in ((False, 0.8), (True, 2.0)):
        v = run.make_vec(a, 1, None, energy_exchange=coupled, command_acceleration=accel)
        try:
            v.seed(2101)
            v.reset()
            e = v.get_attr("unwrapped")[0]
            old = e.state
            v.step(np.array([[0.0, 1.0]], dtype=np.float32))
            s = e.state
            g = e.glider
            before = np.hypot(old.vx - s.wind_x, old.vy - s.wind_y)
            np.testing.assert_allclose(s.airspeed - before, accel, atol=1e-7)
            gross = e._current_thermal_lift + e.wind._turb_z - g.get_sink_rate(s.airspeed, s.bank)
            expected = (
                gross - (s.airspeed**2 - before**2) / (2 * g.G) if coupled else (old.vz + gross) / 2
            )
            np.testing.assert_allclose(s.alt - old.alt, expected, atol=1e-7)
        finally:
            v.close()
