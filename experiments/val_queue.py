#!/usr/bin/env python3
"""Validate every saved checkpoint of some runs on several validation buckets, and tabulate.

Validation uses env seeds 100000 + 1000*k + i for bucket k (see eval_suite.py), never the held-out
test seeds (30000 + 1000*k). Each (checkpoint, bucket) pair is one eval_model.py job; results go to
<out>/<run>_s<seed>_<steps>/<bucket>/summary.json and are skipped if already there.

  python experiments/val_queue.py --runs experiments/results/overnight/o2_hard ... --jobs 2 --watch
  python experiments/val_queue.py --table --out experiments/results/overnight/val
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from soaring_rl.envs.task_generator import REAL_BUCKETS, TEST_BUCKETS  # noqa: E402

NAMES = list({**TEST_BUCKETS, **REAL_BUCKETS})
DEFAULT_BUCKETS = ['boss', 'wind_2', 'wind_4', 'dens_1', 'dens_0.5', 'width_100m']


def checkpoints(run_dirs, every, only=None):
    for rd in run_dirs:
        for sd in sorted(Path(rd).glob('seed*')):
            cfg = sd / 'config.json'
            for m in sorted((sd / 'ckpt').glob('model_*.zip')):
                steps = int(re.search(r'model_(\d+)', m.name).group(1))
                if steps >= 100 and steps % every < 1000 and (not only or steps in only):
                    yield f'{Path(rd).name}_s{sd.name[4:]}_{steps}', m, cfg


def job(a, tag, model, cfg, bucket):
    out = Path(a.out) / tag / bucket
    if (out / 'summary.json').exists():
        return
    cmd = [sys.executable, str(HERE / 'eval_model.py'), '--model', str(model), '--config', str(cfg),
           '--level', f'test:{bucket}', '--eval-episodes', str(a.episodes),
           '--eval-seed-base', str(a.seed_base + 1000 * NAMES.index(bucket)), '--out', str(out)]
    subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   env={**os.environ, 'OMP_NUM_THREADS': '1'})


def table(a):
    rows = []
    for d in sorted(Path(a.out).iterdir()):
        if not d.is_dir():
            continue
        r = {'ckpt': d.name}
        tot, n = 0, 0
        for b in a.buckets:
            f = d / b / 'summary.json'
            if f.exists():
                s = json.load(open(f))
                k = round(s['success'] * a.episodes)
                r[b] = k; tot += k; n += 1
            else:
                r[b] = ''
        r['total'] = tot if n == len(a.buckets) else ''
        rows.append(r)
    with open(Path(a.out) / 'table.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['ckpt', *a.buckets, 'total']); w.writeheader(); w.writerows(rows)
    print(f"{'ckpt':34s}" + ''.join(f'{b[:9]:>10s}' for b in a.buckets) + f"{'total':>8s}")
    for r in rows:
        print(f"{r['ckpt']:34s}" + ''.join(f'{str(r[b]):>10s}' for b in a.buckets) + f"{str(r['total']):>8s}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='*', default=[])
    p.add_argument('--runs-glob', nargs='*', default=[], help='run folders to pick up as they appear, e.g. experiments/results/overnight/o*')
    p.add_argument('--out', default=str(HERE / 'results' / 'overnight' / 'val'))
    p.add_argument('--buckets', nargs='*', default=DEFAULT_BUCKETS)
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--seed-base', type=int, default=100000)
    p.add_argument('--every', type=int, default=250000, help='validate checkpoints at multiples of this')
    p.add_argument('--steps', nargs='*', type=int, default=None, help='only these checkpoint steps')
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--watch', action='store_true', help='keep polling for new checkpoints until --until exists')
    p.add_argument('--until', help='stop watching once this file exists')
    p.add_argument('--table', action='store_true')
    a = p.parse_args()
    if a.table:
        return table(a)
    while True:
        import glob
        runs = list(a.runs) + sorted({r for g in a.runs_glob for r in glob.glob(g) if Path(r).is_dir()})
        todo = [(t, m, c, b) for t, m, c in checkpoints(runs, a.every, a.steps) for b in a.buckets
                if not (Path(a.out) / t / b / 'summary.json').exists()]
        # first come, first served: oldest checkpoint file first
        todo.sort(key=lambda x: x[1].stat().st_mtime)
        todo = todo[:a.jobs * len(a.buckets)]   # re-scan after each slice so new runs get a turn
        if todo:
            with ThreadPoolExecutor(a.jobs) as ex:
                list(ex.map(lambda x: job(a, *x), todo))
            continue
        if not a.watch or (a.until and Path(a.until).exists()):
            break
        time.sleep(60)
    table(a)


if __name__ == '__main__':
    main()
