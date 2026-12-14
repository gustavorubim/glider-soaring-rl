#!/usr/bin/env python3
"""Evaluate one agent on a set of held-out test buckets: --set core (default, the headline benchmark),
stress, real (both), or phase2 (the older random-task buckets); or name them with --buckets.

Bucket k uses env seeds 30000 + 1000*k + i, which training and validation never use. Validation
uses --seed-base 100000 (seeds 100000 + 1000*k + i) for checkpoint selection across conditions.
Writes <out>/<bucket>/{episodes.csv,summary.json,trajectories.pkl} and <out>/suite.csv.

  python experiments/eval_suite.py --model m.zip --config config.json --episodes 30 --out results/suite/agent
  python experiments/eval_suite.py --model m.zip --config config.json --episodes 30 --set stress --out results/suite/agent
  python experiments/eval_suite.py --pilot --out results/suite/pilot
"""
import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from soaring_rl.envs.task_generator import (  # noqa: E402
    CORE_BUCKETS,
    REAL_BUCKETS,
    STRESS_BUCKETS,
    TEST_BUCKETS,
)

ALL_BUCKETS = {**TEST_BUCKETS, **REAL_BUCKETS}   # older buckets keep their index, so their seeds
from thermal_use import thermals_used  # noqa: E402


def run_bucket(a, k, name):
    out = Path(a.out) / name
    if (out / 'summary.json').exists() and not a.force:
        previous = json.loads((out / 'summary.json').read_text())
        if (previous.get('agent') == 'autonomous') != (a.agent == 'autonomous'):
            raise ValueError('Cached results use a different pilot. Use a new output folder or --force.')
        return
    base = ['--level', f'test:{name}', '--eval-episodes', str(a.episodes), '--eval-seed-base', str(a.seed_base + 1000 * k),
            '--out', str(out), '--trajectories']
    if a.pilot:
        cmd = [sys.executable, str(HERE / 'pilot_eval.py'), '--ceiling', str(a.ceiling), '--lift-on', str(a.lift_on),
               '--max-climb', str(a.max_climb)] + base
    else:
        source = ['--agent', a.agent] if a.agent else ['--model', a.model, '--config', a.config]
        cmd = [sys.executable, str(HERE / 'eval_model.py'), *source] + base
        if a.reserve_margin is not None:
            cmd.extend(['--reserve-margin', str(a.reserve_margin)])
        if a.speed_guidance is not None:
            cmd.extend(['--speed-guidance', a.speed_guidance])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, env={**os.environ, 'OMP_NUM_THREADS': '1'})


def main():
    p = argparse.ArgumentParser()
    from profiles import AGENTS
    policy = p.add_mutually_exclusive_group()
    policy.add_argument('--agent', choices=['autonomous', *AGENTS], help='default: autonomous')
    policy.add_argument('--model'); p.add_argument('--config'); p.add_argument('--pilot', action='store_true')
    p.add_argument('--reserve-margin', type=float, help='override reserve in metres above the landout floor')
    p.add_argument('--speed-guidance', choices=['off', 'final', 'cruise', 'route'], help='override the stored model guidance')
    p.add_argument('--ceiling', type=float, default=1600.0); p.add_argument('--lift-on', type=float, default=0.8)
    p.add_argument('--max-climb', type=int, default=400)
    p.add_argument('--episodes', type=int, default=20); p.add_argument('--out', required=True)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--seed-base', type=int, default=30000, help='30000 = held-out test; 100000 = validation'); p.add_argument('--force', action='store_true')
    p.add_argument('--set', choices=['core', 'stress', 'real', 'phase2'], default='core', help='bucket set, unless --buckets is given')
    p.add_argument('--buckets', nargs='*', default=None)
    a = p.parse_args()
    if a.pilot and (a.agent or a.model or a.config):
        p.error('--pilot is a separate controller')
    if not a.pilot and not a.model:
        if a.config:
            p.error('named agents supply their own config')
        a.agent = a.agent or 'autonomous'
    if a.pilot and (a.speed_guidance is not None or a.reserve_margin is not None):
        p.error('guidance and reserve overrides apply to learned policies')
    if not a.buckets:
        a.buckets = {'core': CORE_BUCKETS, 'stress': STRESS_BUCKETS, 'real': CORE_BUCKETS + STRESS_BUCKETS,
                     'phase2': list(TEST_BUCKETS)}[a.set]
    names = list(ALL_BUCKETS)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda n: run_bucket(a, names.index(n), n), a.buckets))
    rows = []
    for n in a.buckets:
        d = Path(a.out) / n; eps = list(csv.DictReader(open(d / 'episodes.csv')))
        tr = pickle.load(open(d / 'trajectories.pkl', 'rb'))
        nth = [thermals_used(t)[0] for t in tr]; fin = [x for x, t in zip(nth, tr) if t['result']['success']]
        f = lambda k: sum(float(e[k]) for e in eps) / len(eps)  # noqa: E731
        rows.append(dict(bucket=n, episodes=len(eps), finished=sum(int(e['success']) for e in eps),
                         crashed=sum(int(e['crash']) for e in eps),
                         timed_out=sum(int(e['timeout']) for e in eps) if 'timeout' in eps[0] else '',
                         progress=round(f('progress'), 3),
                         climb_m=round(f('total_climb_m'), 0), circling_s=round(f('climb_circling_s'), 0),
                         flight_time_s=round(f('flight_time_s'), 0), task_km=round(f('task_total_km'), 1),
                         thermals_per_finished=round(sum(fin) / len(fin), 1) if fin else ''))
    with open(Path(a.out) / 'suite.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(json.dumps(r))


if __name__ == '__main__':
    main()
