#!/usr/bin/env python3
"""Evaluate a saved model on the fixed eval seeds used by experiments/run.py."""
import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run as R  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    from profiles import AGENTS
    source = p.add_mutually_exclusive_group()
    source.add_argument('--agent', choices=AGENTS, help='packaged agent profile (default: completion)')
    source.add_argument('--model')
    p.add_argument('--config', help='config.json of the run (for env/obs settings)')
    p.add_argument('--algo', default='recurrent'); p.add_argument('--obs', default='legacy'); p.add_argument('--reward-mode', default='legacy')
    p.add_argument('--frame-stack', type=int, default=1); p.add_argument('--level', default='easy')
    p.add_argument('--eval-episodes', type=int, default=10); p.add_argument('--eval-seed-base', type=int, default=10_000)
    p.add_argument('--out', required=True); p.add_argument('--trajectories', action='store_true')
    p.add_argument('--lift-sensor', choices=['exact', 'vario', 'off'], default=None, help="override the level's lift reading")
    p.add_argument('--wind-sensor', choices=['exact', 'estimate'], default=None, help="override the level's wind reading")
    p.add_argument('--speed-guidance', choices=['off', 'final', 'cruise', 'route'])
    p.add_argument('--reserve-margin', type=float, help='target metres above the landout floor')
    p.add_argument('--sky-profile', help='override simulated weather profile')
    a = p.parse_args()
    if not a.model:
        if a.config:
            p.error('--config applies to --model; named agents supply their own config')
        from profiles import profile
        model, config, guidance = profile(a.agent or 'completion')
        a.model, a.config = str(model), str(config)
        if a.speed_guidance is None:
            a.speed_guidance = guidance
    return a


def evaluation_args(a):
    cfg = dict(algo=a.algo, obs=a.obs, reward_mode=a.reward_mode, frame_stack=a.frame_stack, energy_ld=20.0, gamma=0.995,
               finish_bonus=300.0, finish_time_bonus=0.0, crash_penalty=100.0, ego_wind=False, cloud_map=False)
    if a.config:
        cfg.update(json.loads(Path(a.config).read_text()))
    # Keep the training environment and reward settings. The requested evaluation level
    # takes precedence over both the training level and the periodic validation level.
    cfg.update(level=a.level, eval_level=None, eval_episodes=a.eval_episodes, eval_seed_base=a.eval_seed_base)
    for field in ('lift_sensor', 'wind_sensor', 'speed_guidance', 'reserve_margin', 'sky_profile'):
        value = getattr(a, field, None)
        if value is not None:
            cfg[field] = value
    return SimpleNamespace(**cfg)


def main():
    a = parse_args()
    ns = evaluation_args(a)
    rec = ns.algo == 'recurrent'
    if rec:
        from sb3_contrib import RecurrentPPO as M
    else:
        from stable_baselines3 import PPO as M
    model = M.load(a.model, device='cpu')
    norm = R.load_normalizer(str(R.REPO / 'checkpoints/bc/normalizer.npz')) if ns.obs == 'legacy' else None
    rows, trajs = R.evaluate(model, ns, norm, rec, trajectories=a.trajectories)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / 'episodes.csv', 'w', newline='') as f:
        keys = sorted({k for r in rows for k in r}); w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('episode', 'eval_seed') and not isinstance(rows[0][k], str)}
    (out / 'summary.json').write_text(json.dumps(dict(model=a.model, level=a.level, **summ), indent=2))
    if trajs:
        import pickle
        pickle.dump(trajs, open(out / 'trajectories.pkl', 'wb'))
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
