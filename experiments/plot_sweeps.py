#!/usr/bin/env python3
"""Held-out sweep, several agents side by side: tasks finished per bucket with Wilson 95% intervals.

  python experiments/plot_sweeps.py --suites results/main results/pr10 results/cap \
      --labels main "PR 10" capped --out sweep3.png
"""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ORDER = ['boss', 'dens_2', 'dens_1', 'dens_0.5', 'dens_0.25', 'dens_0.12', 'width_100m', 'width_250m', 'width_450m',
         'wind_0', 'wind_2', 'wind_4', 'wind_6', 'km_50', 'km_100', 'km_200', 'km_300']
COLORS = ['#9a9a9a', '#f47230', '#257de0', '#00b894']   # baseline grey, then categorical slots in fixed order
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--suites', nargs='+', required=True, help='eval_suite output folders (with suite.csv)')
    p.add_argument('--labels', nargs='+', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    data = [pd.read_csv(Path(s) / 'suite.csv').set_index('bucket') for s in a.suites]
    buckets = [b for b in ORDER if all(b in d.index for d in data)]
    k = len(data)
    w = 0.8 / k
    fig, ax = plt.subplots(figsize=(15, 4.6), dpi=150)
    for i, (d, lab) in enumerate(zip(data, a.labels)):
        fin = [int(d.loc[b, 'finished']) for b in buckets]
        n = [int(d.loc[b, 'episodes']) for b in buckets]
        x = [j + (i - (k - 1) / 2) * w for j in range(len(buckets))]
        rate = [f / m for f, m in zip(fin, n)]
        lo = [r - wilson(f, m)[0] for r, f, m in zip(rate, fin, n)]
        hi = [wilson(f, m)[1] - r for r, f, m in zip(rate, fin, n)]
        ax.bar(x, rate, w * 0.92, color=COLORS[i], label=f'{lab} ({sum(fin)} of {sum(n)})', zorder=2)
        ax.errorbar(x, rate, yerr=[lo, hi], fmt='none', ecolor=INK2, elinewidth=0.8, capsize=2, zorder=3)
    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels(buckets, rotation=30, ha='right', fontsize=8, color=INK)
    ax.set_ylabel('share of tasks finished', color=INK)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    n0 = int(data[0]['episodes'].iloc[0])
    ax.set_title(f'Held-out condition sweep ({n0} unseen tasks per bucket, Wilson 95% intervals)', fontsize=10,
                 color=INK, loc='left')
    fig.tight_layout()
    fig.savefig(a.out, bbox_inches='tight')
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
