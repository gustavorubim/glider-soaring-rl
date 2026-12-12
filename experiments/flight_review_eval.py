"""Replay frozen policies against either simulator revision and record paired episode outcomes."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from stable_baselines3 import PPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sim-root', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--bucket', required=True)
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--seed-base', type=int)
    parser.add_argument('--ground-speed-feature', action='store_true',
                        help='diagnostic control: use the historical speed feature on revised dynamics')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.sim_root.resolve()
    sys.path.insert(0, str(root / 'experiments'))
    import run

    from soaring_rl.envs.task_generator import REAL_BUCKETS, TEST_BUCKETS

    if args.ground_speed_feature:
        class GroundSpeedObservation(run.EgocentricObservationWrapper):
            def observation(self, observation):
                features = super().observation(observation)
                state = self.unwrapped.state
                features[7] = math.sqrt(state.vx**2 + state.vy**2 + state.vz**2)/30.0 - 1.0
                return features
        run.EgocentricObservationWrapper = GroundSpeedObservation

    names = list({**TEST_BUCKETS, **REAL_BUCKETS})
    seed_base = 30000 + 1000 * names.index(args.bucket) if args.seed_base is None else args.seed_base
    torch.set_num_threads(1)
    cfg = json.loads(args.config.read_text())
    vec = run.make_vec(SimpleNamespace(**{**cfg, 'level': 'test:' + args.bucket}), 1, None)
    model = PPO.load(args.model, device='cpu')
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        for seed in range(seed_base, seed_base + args.episodes):
            vec.seed(seed)
            obs = vec.reset()
            env = run.base_env(vec)
            meta = dict(env.task_meta)
            floor = env.min_altitude
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, (info,) = vec.step(action)
                if done[0]:
                    break
            outcome = info.get('outcome')
            if outcome is None:
                # Old simulator. Use only terminal info and the original episode's floor.
                if info['altitude'] < floor:
                    outcome = 'landed_out'
                elif info['task_finished']:
                    outcome = 'finished'
                elif info['TimeLimit.truncated']:
                    outcome = 'timeout'
                else:
                    raise ValueError('Unknown terminal state')
            records.append(dict(seed=seed, bucket=args.bucket, outcome=outcome,
                                progress=round(1-info['distance_to_go']/info['task_distance'], 5),
                                seconds=info['time'], climb_m=round(info['total_climb'], 2),
                                task_km=meta['total_km'], max_time=meta['max_time'],
                                density=meta['thermal_density'], wind=meta['wind_speed'], radius=meta['thermal_radius']))
    finally:
        vec.close()
    with (args.out / 'episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    manifest = dict(simulator=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
                    model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                    config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                    bucket=args.bucket, first_seed=seed_base, episodes=args.episodes,
                    ground_speed_feature=args.ground_speed_feature)
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
