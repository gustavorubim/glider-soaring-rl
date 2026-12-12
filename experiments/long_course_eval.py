#!/usr/bin/env python3
"""Evaluate fixed, public development seeds with verified terminal outcomes."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import run as base
import torch
from stable_baselines3 import PPO

BUCKETS = ('km_200', 'km_300', 'boss', 'width_250m', 'width_450m')


def terminal_outcome(terminated, truncated, finished, altitude, floor):
    if terminated and altitude < floor:
        return 'landed_out'
    if terminated and finished:
        return 'finished'
    if truncated:
        return 'timeout'
    raise ValueError('unexpected episode ending')


class TerminalInfo(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            e = self.unwrapped
            info['outcome'] = terminal_outcome(terminated, truncated, info['task_finished'],
                                              info['altitude'], e.min_altitude)
            info['turnpoints'] = max(0, min(len(e.task.waypoints)-2, e.task.current_waypoint_idx-1))
        return obs, reward, terminated, truncated, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--seed-base', type=int, default=820310)
    opts = parser.parse_args()
    if not 1 <= opts.episodes <= 1000:
        parser.error('--episodes must be 1–1000; buckets reserve disjoint blocks')
    torch.set_num_threads(1)
    cfg = json.loads((opts.model_dir / 'config.json').read_text())
    opts.out.mkdir(parents=True, exist_ok=False)
    inputs = {}
    for name in ('model.zip', 'config.json'):
        with (opts.model_dir / name).open('rb') as stream:
            inputs[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    ref = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=base.REPO, text=True).strip()
    (opts.out / 'manifest.json').write_text(json.dumps({
        'base_commit': ref, 'input_sha256': inputs, 'torch': str(torch.__version__),
        'seeds': {b: list(range(opts.seed_base+1000*i, opts.seed_base+1000*i+opts.episodes))
                  for i, b in enumerate(BUCKETS)},
    }, indent=2) + '\n')
    policy = PPO.load(opts.model_dir / 'model.zip', device='cpu')
    cols = ['bucket', 'seed', 'outcome', 'turnpoints', 'time_s', 'elapsed_fraction',
            'progress', 'task_km', 'density', 'reference_wind_mps', 'radius_m', 'total_climb_m']
    with (opts.out / 'episodes.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        for i, bucket in enumerate(BUCKETS):
            vec = base.make_vec(SimpleNamespace(**{**cfg, 'level': f'test:{bucket}'}), 1, None)
            raw = vec
            while hasattr(raw, 'venv'):
                raw = raw.venv
            raw.envs[0] = TerminalInfo(raw.envs[0])
            assert vec.observation_space.shape == policy.observation_space.shape
            try:
                for j in range(opts.episodes):
                    seed = opts.seed_base + 1000*i + j
                    vec.seed(seed)
                    obs = vec.reset()
                    meta = dict(base.base_env(vec).task_meta)
                    ended = [False]
                    while not ended[0]:
                        action, _ = policy.predict(obs, deterministic=True)
                        obs, _, ended, (info,) = vec.step(action)
                    writer.writerow(dict(bucket=bucket, seed=seed, outcome=info['outcome'], turnpoints=info['turnpoints'],
                                         time_s=info['time'], elapsed_fraction=round(info['time']/meta['max_time'], 4),
                                         progress=round(1-info['distance_to_go']/info['task_distance'], 5),
                                         task_km=round(meta['total_km'], 4), density=round(meta['thermal_density'], 6),
                                         reference_wind_mps=round(meta['wind_speed'], 6), radius_m=meta['thermal_radius'],
                                         total_climb_m=round(info['total_climb'], 2)))
                    stream.flush()
            finally:
                vec.close()


if __name__ == '__main__':
    main()
