#!/usr/bin/env python3
"""Score the scripted thermalling pilot on the fixed eval seeds (same metrics as eval_model.py)."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pretrain_demos import ThermalPilot  # noqa: E402
from run import _cues_near_course, level_cfg  # noqa: E402

from soaring_rl.envs import SoaringEnv  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--eval-episodes', type=int, default=30)
p.add_argument('--eval-seed-base', type=int, default=10_000); p.add_argument('--level', default='easy')
p.add_argument('--trajectories', action='store_true')
p.add_argument('--ceiling', type=float, default=1600.0); p.add_argument('--lift-on', type=float, default=0.8)
p.add_argument('--max-climb', type=int, default=400)
a = p.parse_args(); rows, trajs = [], []
for i in range(a.eval_episodes):
    env = SoaringEnv(**level_cfg(a.level)); env.reset(seed=a.eval_seed_base + i); pilot = ThermalPilot(lift_on=a.lift_on, ceiling=a.ceiling, max_climb=a.max_climb)
    ret, circ, max_alt, done, track = 0.0, 0, env.state.alt, False, []
    wps = [(w.x, w.y, w.radius, w.name) for w in env.task.waypoints]
    meta = {f'task_{k}': (round(v, 3) if isinstance(v, float) else v) for k, v in env.task_meta.items()}
    th = [(t.x, t.y, t.radius, t.strength) for t in env.thermals.thermals]; cues = _cues_near_course(env)
    while not done:
        if a.trajectories:
            s = env.state; track.append((s.x, s.y, s.alt, s.bank, s.vz, env._current_thermal_lift, *env.field_xy(s.x, s.y)))
        _, r, term, trunc, info = env.step(pilot.act(env)); ret += r; done = term or trunc
        max_alt = max(max_alt, info['altitude']); circ += int(info['climb_rate'] > 0.3 and abs(info['bank_angle']) > 15)
    fin = info['outcome'] == 'finished'; crash = info['outcome'] == 'landed_out'
    row = dict(episode=i, eval_seed=a.eval_seed_base + i, success=int(fin), crash=int(crash),
               outcome=info['outcome'], timeout=int(info['outcome'] == 'timeout'),
               progress=1.0 if fin else round(1 - info['distance_to_go'] / info['task_distance'], 4), flight_time_s=info['time'],
               total_climb_m=round(info['total_climb'], 1), max_alt_m=round(max_alt, 1), climb_circling_s=circ,
               time_in_lift_s=info['time_in_thermal'], ret=round(ret, 2))
    row.update({f'term_{k}': round(v, 2) for k, v in info['reward_terms'].items()}); row.update(meta); rows.append(row)
    if a.trajectories:
        trajs.append(dict(eval_seed=a.eval_seed_base + i, track=track, waypoints=wps, thermals=th, cues=cues, result=row))
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
with open(out / 'episodes.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('episode', 'eval_seed') and not isinstance(rows[0][k], str)}
if a.trajectories:
    import pickle
    pickle.dump(trajs, open(out / 'trajectories.pkl', 'wb'))
(out / 'summary.json').write_text(json.dumps(dict(model='scripted pilot', level=a.level, ceiling=a.ceiling, lift_on=a.lift_on, max_climb=a.max_climb, **summ), indent=2)); print(summ)
