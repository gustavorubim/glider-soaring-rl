#!/usr/bin/env python3
"""Score the scripted thermalling pilot on the fixed eval seeds (same metrics as eval_model.py)."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pretrain_demos import ThermalPilot  # noqa: E402
from run import level_cfg  # noqa: E402
from soaring_rl.envs import SoaringEnv  # noqa: E402
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--eval-episodes', type=int, default=30)
p.add_argument('--eval-seed-base', type=int, default=10_000); p.add_argument('--level', default='easy')
a = p.parse_args(); rows = []
for i in range(a.eval_episodes):
    env = SoaringEnv(**level_cfg(a.level)); env.reset(seed=a.eval_seed_base + i); pilot = ThermalPilot()
    ret, circ, max_alt, done = 0.0, 0, env.state.alt, False
    while not done:
        _, r, term, trunc, info = env.step(pilot.act(env)); ret += r; done = term or trunc
        max_alt = max(max_alt, info['altitude']); circ += int(info['climb_rate'] > 0.3 and abs(info['bank_angle']) > 15)
    fin = bool(info['task_finished']); crash = (not fin) and info['altitude'] < env.min_altitude + 1.0 and info['time'] < env.max_time
    row = dict(episode=i, eval_seed=a.eval_seed_base + i, success=int(fin), crash=int(crash),
               progress=1.0 if fin else round(1 - info['distance_to_go'] / info['task_distance'], 4), flight_time_s=info['time'],
               total_climb_m=round(info['total_climb'], 1), max_alt_m=round(max_alt, 1), climb_circling_s=circ,
               time_in_lift_s=info['time_in_thermal'], ret=round(ret, 2))
    row.update({f'term_{k}': round(v, 2) for k, v in info['reward_terms'].items()}); rows.append(row)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
with open(out / 'episodes.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('episode', 'eval_seed')}
(out / 'summary.json').write_text(json.dumps(dict(model='scripted pilot', level=a.level, **summ), indent=2)); print(summ)
