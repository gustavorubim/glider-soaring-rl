#!/usr/bin/env python3
"""Bar charts on the fixed 30-episode test set: metrics with uncertainty, and the energy-reward breakdown.

Usage: python experiments/plot_test.py --dirs final30/baseline_energyscored final30/c5_best1500k --labels Baseline Champion --out plots/
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

C = ['#4C72B0', '#8C8C8C', '#55A868', '#937860', '#8172B3', '#DD8452', '#C44E52']


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, p - (c - h), (c + h) - p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--results', default='experiments/results'); ap.add_argument('--out', required=True)
    ap.add_argument('--task-name', default='easy', help='task label for the title')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dfs = [pd.read_csv(Path(a.results) / d / 'episodes.csv') for d in a.dirs]
    n = len(dfs[0]); x = np.arange(len(dfs))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col, title in [(axes[0, 0], 'success', 'Completion rate (primary)'), (axes[0, 1], 'crash', 'Crash rate')]:
        st = [wilson(df[col].sum(), len(df)) for df in dfs]
        ax.bar(x, [s[0] for s in st], yerr=np.array([[s[1] for s in st], [s[2] for s in st]]), color=C[:len(dfs)], capsize=4)
        for i, df in enumerate(dfs):
            ax.text(i, st[i][0] + 0.02, f'{int(df[col].sum())}/{len(df)}', ha='center', va='bottom', fontsize=9)
        ax.set_ylim(0, 1.15); ax.set_title(title + ' (95% Wilson CI)')
    for ax, col, title in [(axes[0, 2], 'climb_circling_s', 'Circling climb per flight (s)'), (axes[1, 0], 'total_climb_m', 'Total climb per flight (m)'),
                           (axes[1, 1], 'flight_time_s', 'Time aloft (s)'), (axes[1, 2], 'progress', 'Course progress')]:
        m = [df[col].mean() for df in dfs]; se = [df[col].std(ddof=1) / np.sqrt(len(df)) for df in dfs]
        ax.bar(x, m, yerr=se, color=C[:len(dfs)], capsize=4); ax.set_title(title + ' (mean, SE)')
        for i, v in enumerate(m):
            ax.text(i, v, f'{v:.2f}' if abs(v) < 5 else f'{v:.0f}', ha='center', va='bottom', fontsize=9)
    for ax in axes.flat:
        ax.set_xticks(x); ax.set_xticklabels(a.labels, rotation=20, ha='right'); ax.grid(axis='y', alpha=0.3)
    fig.suptitle(f'Test set: the same {n} {a.task_name} tasks (env seeds 10000 to {10000 + n - 1}) for every agent, deterministic policy')
    fig.tight_layout(); fig.savefig(out / 'test_metrics.png', dpi=120); plt.close(fig)

    # energy-reward breakdown per episode (every agent scored under the same energy reward)
    terms = [('term_distance', 'distance closed'), ('term_height', 'height gained or lost'), ('term_time', 'time penalty'), ('term_bonus', 'finish, turnpoint, crash')]
    fig, ax = plt.subplots(figsize=(10, 5)); w = 0.2
    for j, (t, lab) in enumerate(terms):
        vals = [df[t].mean() if t in df else np.nan for df in dfs]
        ax.bar(x + (j - 1.5) * w, vals, w, label=lab, color=['#4C72B0', '#55A868', '#8C8C8C', '#DD8452'][j])
    tot = [df[[t for t, _ in terms]].sum(axis=1).mean() if all(t in df for t, _ in terms) else np.nan for df in dfs]
    ax.plot(x, tot, 'k_', ms=30, mew=2, label='total return')
    ax.axhline(0, color='k', lw=0.8); ax.set_xticks(x); ax.set_xticklabels(a.labels, rotation=20, ha='right')
    ax.set_ylabel('Mean return per flight'); ax.set_title('Energy-reward components on the test set (same reward for every agent)')
    ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3); fig.tight_layout(); fig.savefig(out / 'test_reward_terms.png', dpi=120); plt.close(fig)

    rows = [dict(agent=lab, finished=f"{int(df.success.sum())}/{len(df)}", crashed=f"{int(df.crash.sum())}/{len(df)}",
                 progress=round(df.progress.mean(), 3), climb_m=round(df.total_climb_m.mean()), circling_climb_s=round(df.climb_circling_s.mean()),
                 time_aloft_s=round(df.flight_time_s.mean()),
                 circling_climb_s_finished=round(df.loc[df.success == 1, 'climb_circling_s'].mean()) if df.success.any() else None)
            for lab, df in zip(a.labels, dfs)]
    pd.DataFrame(rows).to_csv(out / 'test_summary.csv', index=False); print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
