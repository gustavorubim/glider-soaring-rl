#!/usr/bin/env python3
"""Validation finished (of 120) against fine-tuning steps, from val_queue's table.csv.

  python experiments/plot_val_curves.py --table val/table.csv --runs o14_coursecopy_s0 o14_coursecopy_s1 \
      --highlight o22_ent0_s0_500000 --ref main=18 "course zero-shot=20" --out val_curves.png
"""
import argparse
import re

import matplotlib.pyplot as plt
import pandas as pd

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600']
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--table', required=True)
    p.add_argument('--runs', nargs='+', required=True, help='run name prefixes (before _<step>) to draw in colour')
    p.add_argument('--background', default=r'o1[4-6]_|o22_', help='regex of other runs drawn in grey')
    p.add_argument('--highlight', default=None, help='one ckpt to mark, e.g. o22_ent0_s0_500000')
    p.add_argument('--ref', nargs='*', default=[], help='label=value reference lines')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    t = pd.read_csv(a.table).dropna()
    m = t.ckpt.str.extract(r'^(.*)_(\d+)$')
    t = t.assign(run=m[0], step=pd.to_numeric(m[1]) / 1e6).dropna(subset=['run'])
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for run, g in t[t.run.str.match(a.background) & ~t.run.isin(a.runs)].groupby('run'):
        g = g.sort_values('step')
        ax.plot(g.step, g.total, color='#c9c9c9', lw=1, zorder=1)
    for i, run in enumerate(a.runs):
        g = t[t.run == run].sort_values('step')
        ax.plot(g.step, g.total, color=SERIES[i], lw=2, marker='o', ms=5, label=run, zorder=3)
    for r in a.ref:
        lab, v = r.rsplit('=', 1)
        ax.axhline(float(v), color=INK2, lw=1, ls='--', zorder=2)
        ax.text(1.98, float(v) + 0.3, f'{lab} ({v})', color=INK2, va='bottom', ha='right', fontsize=8)
    if a.highlight:
        h = t[t.ckpt == a.highlight].iloc[0]
        ax.plot(h.step, h.total, marker='*', ms=14, color=INK, zorder=4)
        ax.annotate(f'selected: {h.run} at {h.step * 1000:.0f}k ({h.total:.0f})', (h.step, h.total), xytext=(12, 4),
                    textcoords='offset points', fontsize=8, color=INK)
    ax.set_xlabel('fine-tuning steps (millions)', color=INK)
    ax.set_ylabel('validation tasks finished (of 120)', color=INK)
    ax.set_xlim(0.15, 2.05)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.set_title('Course-frame fine-tunes peak at 250k to 500k steps, then decline (grey: other seeds and variants)',
                 fontsize=9, color=INK, loc='left')
    fig.tight_layout()
    fig.savefig(a.out, bbox_inches='tight')
    print(re.sub(r'\s+', ' ', f'wrote {a.out}'))


if __name__ == '__main__':
    main()
