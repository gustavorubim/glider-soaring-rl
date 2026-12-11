"""Realistic sky (cloud map, sensors, drift) and the committed final agent."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from soaring_rl.envs import SoaringEnv
from soaring_rl.envs.clouds import CELL_M, FWD0_M, GRID, N_MAP, Cues, cloud_map

REPO = Path(__file__).resolve().parent.parent
MODEL = REPO / 'models' / 'cloud_map_agent'


def _cues(x, y, s=2.0):
    return Cues(np.array(x, float), np.array(y, float), np.full(len(x), s), np.ones(len(x), bool))


def test_cloud_map_empty_and_range():
    assert np.all(cloud_map(_cues([], []), 0.0, 0.0, 0.0) == 0)
    m = cloud_map(_cues([0, 3000, -2000], [5000, 1000, 2000]), 0.0, 0.0, 0.0)
    assert m.shape == (N_MAP,) and m.min() >= 0 and m.max() < 1


def test_cloud_map_is_egocentric():
    # heading 0 is north (+y); a cue straight ahead lands in the centre column of its forward row
    row = GRID // 2
    fwd = FWD0_M + row * CELL_M
    m = cloud_map(_cues([0.0], [fwd]), 0.0, 0.0, 0.0).reshape(GRID, GRID)
    assert np.unravel_index(m.argmax(), m.shape) == (row, GRID // 2)
    # the same cue seen while heading east (pi/2) sits to the left
    m = cloud_map(_cues([0.0], [fwd]), 0.0, 0.0, np.pi / 2).reshape(GRID, GRID)
    assert np.unravel_index(m.argmax(), m.shape)[1] < GRID // 2


def _boss_env(**kw):
    sys.path.insert(0, str(REPO / 'experiments'))
    import run as R
    return SoaringEnv(**R.level_cfg('test:boss'), **kw)


def test_boss_uses_realistic_sensors_and_drift():
    e = _boss_env()
    e.reset(seed=39000)
    assert e.lift_sensor == 'vario' and e.wind_sensor == 'estimate' and e.thermal_drift


def test_same_seed_same_task():
    a, b = _boss_env(), _boss_env()
    a.reset(seed=39001); b.reset(seed=39001)
    ia = a.step(np.zeros(2, np.float32))[4]; ib = b.step(np.zeros(2, np.float32))[4]
    assert ia['task_distance'] == ib['task_distance'] and ia['distance_to_go'] == ib['distance_to_go']


@pytest.mark.skipif(not (MODEL / 'model.zip').exists(), reason='committed model missing')
def test_committed_model_runs():
    sys.path.insert(0, str(REPO / 'experiments'))
    import run as R
    from stable_baselines3 import PPO
    cfg = json.loads((MODEL / 'config.json').read_text())
    a = SimpleNamespace(**{k: cfg[k] for k in ('obs', 'frame_stack', 'ego_wind', 'cloud_map', 'reward_mode', 'energy_ld',
                                               'finish_bonus', 'finish_time_bonus', 'crash_penalty')},
                        level='test:boss', lift_sensor=None, wind_sensor=None)
    v = R.make_vec(a, 1, None)
    model = PPO.load(str(MODEL / 'model.zip'), device='cpu')
    assert model.observation_space.shape == v.observation_space.shape
    v.seed(39000); obs = v.reset()
    for _ in range(50):
        act, _ = model.predict(obs, deterministic=True)
        assert np.all(np.abs(act) <= 1.0)
        obs, *_ = v.step(act)
