#!/usr/bin/env python3
"""Compare two agents on the held-out condition sweep: table, charts and side-by-side GIFs for a PR.

Both inputs are eval_suite.py outputs (with trajectories) on the same buckets and seeds.

  python experiments/compare.py --base experiments/results/overnight/test/main \
      --cand experiments/results/overnight/test/o3 --labels "main" "o3 wind-aware" \
      --out docs/media/overnight/o3 --gif-buckets boss wind_2 wind_4

Writes <out>/sweep.png (tasks finished per bucket, Wilson 95% intervals), <out>/quality.png
(speed and climb per km on finished flights, crashes), <out>/table.md and <out>/gif_<bucket>.gif.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
C = ['#8C8C8C', '#2f6db5']


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(d, b):
    f = Path(d) / b / 'episodes.csv'
    return list(csv.DictReader(open(f))) if f.exists() else None


def stats(eps):
    n = len(eps)
    fin = [e for e in eps if int(e['success'])]
    sp = [float(e['task_total_km']) / (float(e['flight_time_s']) / 3600) for e in fin]
    cpk = [float(e['total_climb_m']) / float(e['task_total_km']) for e in fin]
    return dict(n=n, fin=len(fin), crash=sum(int(e['crash']) for e in eps),
                prog=np.mean([float(e['progress']) for e in eps]),
                speed=np.mean(sp) if sp else np.nan, climb_per_km=np.mean(cpk) if cpk else np.nan)


def paired(base, cand):
    """Tasks finished by one agent only (same seeds), as a sign-test style count."""
    b = {e['eval_seed']: int(e['success']) for e in base}
    c = {e['eval_seed']: int(e['success']) for e in cand}
    only_c = sum(1 for s in b if c.get(s) == 1 and b[s] == 0)
    only_b = sum(1 for s in b if c.get(s) == 0 and b[s] == 1)
    return only_b, only_c


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True); p.add_argument('--cand', required=True)
    p.add_argument('--labels', nargs=2, default=['main', 'candidate'])
    p.add_argument('--out', required=True)
    p.add_argument('--buckets', nargs='*', default=None)
    p.add_argument('--gif-buckets', nargs='*', default=[])
    p.add_argument('--frames', type=int, default=120, help='GIF: about this many frames')
    a = p.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    buckets = a.buckets or [d.name for d in sorted(Path(a.cand).iterdir()) if (d / 'episodes.csv').exists()]
    buckets = [b for b in buckets if load(a.base, b) and load(a.cand, b)]
    S = {b: (stats(load(a.base, b)), stats(load(a.cand, b))) for b in buckets}

    # table
    lines = [f'| Bucket | {a.labels[0]} finished | {a.labels[1]} finished | only {a.labels[0]} / only {a.labels[1]} '
             f'| crashed | speed km/h (finished) | climb m per km (finished) |', '|---|---|---|---|---|---|---|']
    tb = tc = 0
    for b in buckets:
        s0, s1 = S[b]; ob, oc = paired(load(a.base, b), load(a.cand, b))
        tb += s0['fin']; tc += s1['fin']
        f = lambda v: '' if np.isnan(v) else f'{v:.0f}'  # noqa: E731
        mark = '**' if s1['fin'] > s0['fin'] else ''
        lines.append(f"| {b} | {s0['fin']}/{s0['n']} | {mark}{s1['fin']}/{s1['n']}{mark} | {ob} / {oc} | "
                     f"{s0['crash']} → {s1['crash']} | {f(s0['speed'])} → {f(s1['speed'])} | "
                     f"{f(s0['climb_per_km'])} → {f(s1['climb_per_km'])} |")
    lines.append(f'| **total** | **{tb}** | **{tc}** | | | | |')
    (out / 'table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))

    # sweep chart
    x = np.arange(len(buckets)); w = 0.38
    fig, ax = plt.subplots(figsize=(max(8, 0.62 * len(buckets) + 2), 3.8))
    for j in range(2):
        k = np.array([S[b][j]['fin'] for b in buckets]); n = np.array([S[b][j]['n'] for b in buckets])
        lo, hi = zip(*[wilson(ki, ni) for ki, ni in zip(k, n)])
        ax.bar(x + (j - 0.5) * w, k / n, w, color=C[j], label=f'{a.labels[j]} ({k.sum()} finished)')
        ax.errorbar(x + (j - 0.5) * w, k / n, yerr=[k / n - np.array(lo), np.array(hi) - k / n], fmt='none',
                    ecolor='#333', lw=0.8, capsize=2)
    ax.set_xticks(x); ax.set_xticklabels(buckets, rotation=35, ha='right', fontsize=8)
    ax.set_ylabel('tasks finished'); ax.set_ylim(0, 1.05); ax.legend(fontsize=8, frameon=False)
    ax.set_title('Held-out condition sweep (30 tasks per bucket, Wilson 95% intervals)', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False); fig.tight_layout(); fig.savefig(out / 'sweep.png', dpi=130); plt.close(fig)

    # quality chart
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, key, title in zip(axs, ('speed', 'climb_per_km', 'crash'),
                              ('Speed on finished tasks (km/h)', 'Climb needed per km (m/km, finished)', 'Crashes (of 30)')):
        for j in range(2):
            ax.bar(x + (j - 0.5) * w, [S[b][j][key] for b in buckets], w, color=C[j], label=a.labels[j])
        ax.set_xticks(x); ax.set_xticklabels(buckets, rotation=45, ha='right', fontsize=7)
        ax.set_title(title, fontsize=9); ax.spines[['top', 'right']].set_visible(False)
    axs[0].legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(out / 'quality.png', dpi=130); plt.close(fig)

    # GIFs: same task, both agents. Prefer a task only the candidate finished, then one both finished.
    for b in a.gif_buckets:
        eb, ec = load(a.base, b), load(a.cand, b)
        if not eb or not ec:
            continue
        sb = {e['eval_seed']: e for e in eb}
        def key(e):  # noqa: E306
            o = sb[e['eval_seed']]
            return (int(e['success']) - int(o['success']), int(e['success']), float(e['progress']) - float(o['progress']))
        best = max(ec, key=key); seed = int(best['eval_seed'])
        T = max(float(best['flight_time_s']), float(sb[best['eval_seed']]['flight_time_s']))
        raw = out / f'gif_{b}.raw.gif'
        cmd = [sys.executable, str(HERE / 'gif.py'), '--a', str(Path(a.base) / b / 'trajectories.pkl'),
               '--b', str(Path(a.cand) / b / 'trajectories.pkl'), '--labels', *a.labels, '--seed', str(seed),
               '--level', f'test:{b}', '--cues', '--speed', str(max(10, int(np.ceil(T / a.frames)))), '--fps', '8',
               '--bg-every', '6', '--out', str(raw), '--title', f'{b}: held-out task {seed}, same task for both agents']
        subprocess.run(cmd, check=False)
        # a 64-colour palette at 720 px cuts matplotlib's GIFs about tenfold (as in sweep_gifs.py)
        vf = 'scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-vf', vf, str(out / f'gif_{b}.gif')], check=False)
        raw.unlink(missing_ok=True)
        print('gif', b, seed)


if __name__ == '__main__':
    main()
