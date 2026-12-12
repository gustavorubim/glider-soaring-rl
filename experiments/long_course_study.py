#!/usr/bin/env python3
"""Matched PPO fine-tune: add long courses, without changing reward or sensors."""
import argparse
import csv
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import run as base
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from soaring_rl.envs.task_generator import CURRICULUM  # noqa: E402


@dataclass(frozen=True)
class LongMix:
    """Half the task resets preserve the existing curriculum."""
    long_fraction: float = 0.5

    def __call__(self, rng):
        length = replace(CURRICULUM, total_km=(175.0, 300.0))
        return (length if rng.random() < self.long_fraction else CURRICULUM)(rng)


class Curves(BaseCallback):
    def __init__(self, path, env):
        super().__init__()
        self.path, self.env, self.started = path, env, time.monotonic()
        self.rows = []

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        sizes = [float(e.unwrapped.task.total_distance) / 1000 for e in self.env.envs]
        self.rows.append(dict(steps=self.num_timesteps, seconds=round(time.monotonic()-self.started, 2),
                              mean_active_km=round(float(np.mean(sizes)), 2),
                              mean_recent_return=round(float(np.mean([ep['r'] for ep in self.model.ep_info_buffer])), 3)
                              if self.model.ep_info_buffer else ''))
        with self.path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=['control', 'longmix'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=310)
    parser.add_argument('--steps', type=int, default=131072)
    opts = parser.parse_args()
    if opts.steps < 4096 or opts.steps % 4096:
        parser.error('--steps must be a positive multiple of 4096')
    torch.set_num_threads(1)
    preset, cfg_fn = '_long_study', base.level_cfg
    sampler = LongMix() if opts.arm == 'longmix' else CURRICULUM
    base.level_cfg = lambda name: {'task_sampler': sampler} if name == preset else cfg_fn(name)
    ref = base.REPO / 'models/cloud_map_agent_course'
    cfg = json.loads((ref / 'config.json').read_text())
    opts.out.mkdir(parents=True, exist_ok=False)
    a = SimpleNamespace(**{**cfg, 'level': preset})
    env = base.make_vec(a, 4, None)
    raw = env
    while hasattr(raw, 'venv'):
        raw = raw.venv
    try:
        init = PPO.load(ref / 'model.zip', device='cpu')
        model = PPO('MlpPolicy', env, device='cpu', seed=opts.seed, n_steps=1024,
                    batch_size=256, n_epochs=5, learning_rate=1e-5, gamma=0.995,
                    gae_lambda=0.95, ent_coef=0.0, target_kl=0.015,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])))
        model.policy.load_state_dict(init.policy.state_dict())
        del init
        (opts.out / 'config.json').write_text(json.dumps({
            **cfg, 'study_arm': opts.arm, 'seed': opts.seed, 'timesteps': opts.steps,
            'study_sampler': repr(sampler), 'lr': 1e-5, 'n_steps': 1024,
            'batch_size': 256, 'n_epochs': 5, 'gamma': .995, 'gae_lambda': .95,
            'ent_coef': 0., 'target_kl': .015, 'torch': str(torch.__version__),
        }, indent=2) + '\n')
        curves = Curves(opts.out / 'training.csv', raw)
        model.learn(total_timesteps=opts.steps, callback=curves)
        model.save(opts.out / 'model.zip')
        print(json.dumps(dict(arm=opts.arm, timesteps=model.num_timesteps,
                              wall_s=round(time.monotonic()-curves.started, 2))), flush=True)
    finally:
        env.close()
        base.level_cfg = cfg_fn


if __name__ == '__main__':
    main()
