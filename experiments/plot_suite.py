#!/usr/bin/env python3
"""Compare agents on the held-out test suite: completion per bucket (Wilson 95% CI), climb and circling.

  python experiments/plot_suite.py --agents name=results/suite/dir ... --out plots/suite
"""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--agents', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--title', default='Held-out test suite: unseen tasks, 20 per group')
    ap.add_argument('--divider', type=float, default=4.6, help='x of the out-of-training-range line; negative for none')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = {}
    for spec in a.agents:
        name, d = spec.split('=', 1); data[name] = {r['bucket']: r for r in csv.DictReader(open(Path(d) / 'suite.csv'))}
    buckets = list(next(iter(data.values())))
    x = np.arange(len(buckets)); w = 0.8 / len(data)
    fig, axs = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    for i, (name, rows) in enumerate(data.items()):
        k = np.array([int(rows[b]['finished']) for b in buckets]); n = np.array([int(rows[b]['episodes']) for b in buckets])
        lo, hi = zip(*[wilson(kk, nn) for kk, nn in zip(k, n)]); p = k / n
        axs[0].bar(x + i * w, p, w, yerr=[p - np.array(lo), np.array(hi) - p], capsize=2, label=name)
        axs[1].bar(x + i * w, [float(rows[b]['climb_m']) for b in buckets], w, label=name)
        axs[2].bar(x + i * w, [float(rows[b]['circling_s']) for b in buckets], w, label=name)
    axs[0].set_ylabel('completion rate'); axs[0].set_ylim(0, 1.05); axs[0].legend(ncol=len(data), fontsize=9)
    axs[1].set_ylabel('metres climbed per flight'); axs[2].set_ylabel('circling climb s per flight')
    for ax in axs:
        ax.grid(axis='y', alpha=0.3)
        if a.divider >= 0:
            ax.axvline(a.divider, color='k', lw=0.8, ls='--')
    if a.divider >= 0:
        axs[0].text(a.divider + 0.1, 0.97, 'outside training range ->', fontsize=9, va='top')
    axs[2].set_xticks(x + w * (len(data) - 1) / 2); axs[2].set_xticklabels([b.replace('_', '\n', 1) for b in buckets], fontsize=8)
    fig.suptitle(a.title); fig.tight_layout()
    fig.savefig(out / 'suite_comparison.png', dpi=110)
    with open(out / 'suite_summary.csv', 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['agent', 'bucket', 'finished', 'episodes', 'crashed', 'progress', 'climb_m', 'circling_s', 'thermals_per_finished'])
        for name, rows in data.items():
            for b in buckets:
                r = rows[b]; wr.writerow([name, b, r['finished'], r['episodes'], r['crashed'], r['progress'], r['climb_m'], r['circling_s'], r['thermals_per_finished']])
            tot = sum(int(rows[b]['finished']) for b in buckets); N = sum(int(rows[b]['episodes']) for b in buckets)
            print(f'{name}: {tot}/{N} finished overall')


if __name__ == '__main__':
    main()
