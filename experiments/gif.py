#!/usr/bin/env python3
"""Side-by-side flight GIF: two policies on the same eval seed (same task, thermals, start).

Usage: python experiments/gif.py --a base/trajectories.pkl --b chal/trajectories.pkl \
       --labels Baseline Challenger --seed 10003 --out flight.gif
Trajectories come from experiments/eval_model.py --trajectories (dt = 1 s per step).
"""
import argparse, pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
import numpy as np

C = ['#4C72B0', '#DD8452']


def pick(trajs, seed):
    return next(t for t in trajs if t['eval_seed'] == seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--a', required=True); p.add_argument('--b', required=True)
    p.add_argument('--labels', nargs=2, default=['Baseline', 'Challenger'])
    p.add_argument('--seed', type=int, required=True); p.add_argument('--out', required=True)
    p.add_argument('--speed', type=int, default=20, help='simulated seconds per frame')
    p.add_argument('--fps', type=int, default=15); p.add_argument('--level', default='easy')
    a = p.parse_args()
    eps = [pick(pickle.load(open(a.a, 'rb')), a.seed), pick(pickle.load(open(a.b, 'rb')), a.seed)]
    tracks = [np.array(e['track']) for e in eps]  # x, y, alt, bank, vz, lift
    # rebuild the task layout from the seed (trajectory files written before the auto-reset fix
    # stored the next episode's layout)
    import sys; from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from run import level_cfg
    from soaring_rl.envs import SoaringEnv
    env = SoaringEnv(**level_cfg(a.level)); env.reset(seed=a.seed)
    wps = [(w.x, w.y, w.radius, w.name) for w in env.task.waypoints]
    ths = [(t.x, t.y, t.radius, t.strength) for t in env.thermals.thermals]
    assert np.hypot(env.state.x - tracks[0][0, 0], env.state.y - tracks[0][0, 1]) < 1.0, 'seed does not match trajectory'
    allx = np.concatenate([t[:, 0] for t in tracks] + [np.array([w[0] for w in wps])])
    ally = np.concatenate([t[:, 1] for t in tracks] + [np.array([w[1] for w in wps])])
    pad = 3000
    xl, yl = (allx.min() - pad, allx.max() + pad), (ally.min() - pad, ally.max() + pad)
    T = max(len(t) for t in tracks)
    amax = max(t[:, 2].max() for t in tracks) + 100

    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.3])
    maps = [fig.add_subplot(gs[0, i]) for i in range(2)]
    alt_ax = fig.add_subplot(gs[1, :])
    lines, dots, texts, alines = [], [], [], []
    for i, ax in enumerate(maps):
        for (tx, ty, tr, ts) in ths:
            if xl[0] - tr < tx < xl[1] + tr and yl[0] - tr < ty < yl[1] + tr:
                ax.add_patch(Circle((tx, ty), tr, color='#2ca02c', alpha=min(0.08 + 0.12 * ts, 0.4), lw=0))
        for j, (wx, wy, wr, wn) in enumerate(wps):
            ax.add_patch(Circle((wx, wy), wr, fill=False, ls='--', color='k', lw=1))
            if wn == 'Finish' and np.hypot(wx - wps[0][0], wy - wps[0][1]) < 1:
                continue  # same cylinder as the start, labelled once
            ax.text(wx, wy, 'Start/Finish' if wn == 'Start' else (wn or f'WP{j}'), ha='center', va='center', fontsize=8)
        ax.plot([w[0] for w in wps], [w[1] for w in wps], color='gray', lw=0.6, ls=':')
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        res = eps[i]['result']
        outcome = 'finished' if res['success'] else ('crashed' if res['crash'] else 'timed out')
        from thermal_use import thermals_used
        nth = thermals_used(eps[i])[0]
        ax.set_title(f"{a.labels[i]}: {outcome}, progress {res['progress']:.0%}, {nth} thermal{'s' * (nth != 1)} used",
                     color=C[i], fontsize=11)
        lines.append(ax.plot([], [], color=C[i], lw=1.4)[0]); dots.append(ax.plot([], [], 'o', color=C[i], ms=6)[0])
        # put the readout in the map corner farthest from any waypoint, so it never hides one
        fx = [(w[0] - xl[0]) / (xl[1] - xl[0]) for w in wps]; fy = [(w[1] - yl[0]) / (yl[1] - yl[0]) for w in wps]
        cx, cy = max([(0.02, 0.98), (0.98, 0.98), (0.02, 0.02), (0.98, 0.02)],
                     key=lambda c: min(np.hypot(c[0] - u, c[1] - v) for u, v in zip(fx, fy)))
        texts.append(ax.text(cx, cy, '', transform=ax.transAxes, va='top' if cy > 0.5 else 'bottom',
                             ha='left' if cx < 0.5 else 'right', fontsize=9, family='monospace',
                             bbox=dict(facecolor='white', alpha=0.8, lw=0)))
        alines.append(alt_ax.plot([], [], color=C[i], lw=1.6, label=a.labels[i])[0])
    alt_ax.axhline(150, color='r', lw=0.8, ls='--'); alt_ax.text(5, 160, 'crash floor 150 m', color='r', fontsize=8)
    alt_ax.set_xlim(0, T); alt_ax.set_ylim(0, amax); alt_ax.set_xlabel('Time aloft (s)'); alt_ax.set_ylabel('Altitude (m)')
    alt_ax.legend(loc='upper right'); alt_ax.grid(alpha=0.3)
    green = Circle((0, 0), 1, color='#2ca02c', alpha=0.3)
    fig.legend([green], ['thermal (darker = stronger)'], loc='lower left', fontsize=8)
    fig.suptitle(f'Same task, thermals and start (eval seed {a.seed})', fontsize=12)
    fig.tight_layout()

    frames = list(range(0, T, a.speed)) + [T - 1] * a.fps  # hold the last frame for a second

    def draw(k):
        for i, t in enumerate(tracks):
            n = min(k + 1, len(t))
            lines[i].set_data(t[:n, 0], t[:n, 1]); dots[i].set_data([t[n - 1, 0]], [t[n - 1, 1]])
            alines[i].set_data(np.arange(n), t[:n, 2])
            climb = np.clip(np.diff(t[:n, 2]), 0, None).sum() if n > 1 else 0.0
            res = eps[i]['result']
            end = 'finished' if res['success'] else ('crashed' if res['crash'] else 'timed out')
            state = f' ({end})' if n == len(t) and k >= len(t) - 1 else ''
            texts[i].set_text(f't aloft {n:5d} s{state}\nalt     {t[n-1,2]:5.0f} m\nvario  {t[n-1,4]:+5.1f} m/s\n'
                              f'bank   {np.degrees(t[n-1,3]):+5.0f} deg\nclimbed {climb:5.0f} m')
        return lines + dots + texts + alines

    FuncAnimation(fig, draw, frames=frames, blit=False).save(a.out, writer=PillowWriter(fps=a.fps), dpi=72)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
