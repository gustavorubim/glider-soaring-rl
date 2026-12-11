#!/usr/bin/env python3
"""Compare experiment runs: learning curves (vs env steps and vs wall-clock, seed bands),
final eval metrics and reward-term breakdown.

Usage: python experiments/plot.py --runs baseline energy --labels Baseline Challenger --out plots/
Reads experiments/results/<run>/seed*/{eval.csv,train.csv,final_eval_episodes.csv,summary.json}.
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860']
CURVES = [('progress', 'Task progress (fraction of course)'), ('success', 'Success rate (finished)'),
          ('total_climb_m', 'Total climb per flight (m)'), ('flight_time_s', 'Time aloft (s)')]
FINAL = [('success', 'Success rate'), ('crash', 'Crash rate'), ('progress', 'Progress'),
         ('total_climb_m', 'Total climb (m)'), ('flight_time_s', 'Time aloft (s)'), ('climb_circling_s', 'Circling climb (s)')]


def load(results, run):
    seeds = sorted((Path(results) / run).glob('seed*'))
    ev = [pd.read_csv(s / 'eval.csv').assign(seed=s.name) for s in seeds if (s / 'eval.csv').exists()]
    fin = [pd.read_csv(s / 'final_eval_episodes.csv').assign(seed=s.name) for s in seeds if (s / 'final_eval_episodes.csv').exists()]
    summ = [json.loads((s / 'summary.json').read_text()) for s in seeds if (s / 'summary.json').exists()]
    return pd.concat(ev) if ev else None, pd.concat(fin) if fin else None, summ


def band(ax, df, x, y, color, label):
    g = df.groupby(x)[y]
    m, lo, hi = g.mean(), g.min(), g.max()
    n = df['seed'].nunique()
    ax.plot(m.index, m.values, color=color, lw=2, label=f'{label} (n={n})')
    ax.fill_between(m.index, lo.values, hi.values, color=color, alpha=0.2, lw=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True); p.add_argument('--labels', nargs='+')
    p.add_argument('--results', default='experiments/results'); p.add_argument('--out', required=True)
    a = p.parse_args()
    labels = a.labels or a.runs
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data = {r: load(a.results, r) for r in a.runs}

    # 1. learning curves vs env steps and vs wall-clock (mean line, min-max band across seeds)
    for xcol, xlab, fname in [('timesteps', 'Environment steps', 'curves_vs_steps.png'),
                              ('train_wallclock_s', 'Training wall-clock (min)', 'curves_vs_wallclock.png')]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for (col, title), ax in zip(CURVES, axes.flat):
            for i, (r, lab) in enumerate(zip(a.runs, labels)):
                ev = data[r][0]
                if ev is None:
                    continue
                ev = ev.copy()
                if xcol == 'train_wallclock_s':
                    # seeds evaluate at the same steps but different times: align on the eval index
                    ev['idx'] = ev.groupby('seed').cumcount()
                    t = ev.groupby('idx')['train_wallclock_s'].mean() / 60
                    ev['xw'] = ev['idx'].map(t)
                    band(ax, ev, 'xw', col, COLORS[i], lab)
                else:
                    band(ax, ev, xcol, col, COLORS[i], lab)
            ax.set_title(title); ax.set_xlabel(xlab); ax.grid(alpha=0.3)
        axes[0, 0].legend()
        fig.suptitle('Evaluation during training (fixed eval episodes per point: 10 on test seeds for baseline to c4, 20 on validation seeds from c5; band = min to max over training seeds)', fontsize=10)
        fig.tight_layout(); fig.savefig(out / fname, dpi=120); plt.close(fig)

    # 2. final evaluation metrics, bars = mean over training seeds, whiskers = seed std
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for (col, title), ax in zip(FINAL, axes.flat):
        means, stds = [], []
        for r in a.runs:
            fin = data[r][1]
            per_seed = fin.groupby('seed')[col].mean() if fin is not None and col in fin else pd.Series([np.nan])
            means.append(per_seed.mean()); stds.append(per_seed.std(ddof=0))
        ax.bar(range(len(a.runs)), means, yerr=stds, color=COLORS[:len(a.runs)], capsize=4)
        ax.set_xticks(range(len(a.runs))); ax.set_xticklabels(labels, rotation=15); ax.set_title(title); ax.grid(axis='y', alpha=0.3)
        for i, m in enumerate(means):
            if np.isfinite(m):
                ax.text(i, m, f'{m:.2f}' if abs(m) < 10 else f'{m:.0f}', ha='center', va='bottom', fontsize=9)
    fig.suptitle('Final in-training evaluation (see test_metrics.png for the 30-episode test set)')
    fig.tight_layout(); fig.savefig(out / 'final_metrics.png', dpi=120); plt.close(fig)

    # 3. reward-term breakdown (energy reward terms: distance, height, time, bonus), per-episode means
    terms = ['term_distance', 'term_height', 'term_time', 'term_bonus']
    fig, ax = plt.subplots(figsize=(8, 5)); x = np.arange(len(a.runs)); w = 0.2
    for j, t in enumerate(terms):
        vals = [data[r][1][t].mean() if data[r][1] is not None and t in data[r][1] else np.nan for r in a.runs]
        ax.bar(x + (j - 1.5) * w, vals, w, label=t.replace('term_', ''), color=COLORS[j])
    ax.axhline(0, color='k', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('Return per episode'); ax.set_title('Reward breakdown at final evaluation (energy reward terms)')
    ax.legend(); ax.grid(axis='y', alpha=0.3); fig.tight_layout(); fig.savefig(out / 'reward_terms.png', dpi=120); plt.close(fig)

    # 4. training throughput
    fig, ax = plt.subplots(figsize=(6, 4))
    sps = [np.mean([s['train_sps'] for s in data[r][2]]) if data[r][2] else np.nan for r in a.runs]
    ax.bar(range(len(a.runs)), sps, color=COLORS[:len(a.runs)]); ax.set_xticks(range(len(a.runs))); ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel('Env steps per second'); ax.set_title('Training throughput (4 CPUs, 3 seeds in parallel)')
    for i, v in enumerate(sps):
        ax.text(i, v, f'{v:.0f}', ha='center', va='bottom')
    fig.tight_layout(); fig.savefig(out / 'throughput.png', dpi=120); plt.close(fig)

    # summary table
    rows = []
    for r, lab in zip(a.runs, labels):
        ev, fin, summ = data[r]
        row = dict(run=r, label=lab, seeds=len(summ))
        if fin is not None:
            for col, _ in FINAL:
                ps = fin.groupby('seed')[col].mean(); row[col] = round(ps.mean(), 3); row[col + '_sd'] = round(ps.std(ddof=0), 3)
        if summ:
            row['train_sps'] = round(np.mean([s['train_sps'] for s in summ]), 1)
            row['train_min'] = round(np.mean([s['train_wallclock_s'] for s in summ]) / 60, 1)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
