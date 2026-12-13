#!/usr/bin/env python3
"""Flight GIF: one or two panels, each a flight from a trajectory file.

Two policies on the same eval seed (same task, thermals, start):
  python experiments/gif.py --a base/trajectories.pkl --b chal/trajectories.pkl \
         --labels Baseline Challenger --seed 10003 --out flight.gif
Any flights, each with its own seed and level (for example one agent in two skies):
  python experiments/gif.py --panel dens_2/trajectories.pkl 40000 test:dens_2 "2 per km2" \
         --panel dens_0.5/trajectories.pkl 42000 test:dens_0.5 "0.5 per km2" --cues --out sweep.gif
Trajectories come from experiments/eval_model.py --trajectories (dt = 1 s per step).
"""
import argparse
import pickle
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import EllipseCollection
from matplotlib.patches import Circle

C = ['#4C72B0', '#DD8452']


def pick(trajs, seed):
    return next(t for t in trajs if t['eval_seed'] == seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--a'); p.add_argument('--b')
    p.add_argument('--labels', nargs=2, default=['Baseline', 'Challenger'])
    p.add_argument('--seed', type=int); p.add_argument('--level', default='easy')
    p.add_argument('--panel', nargs=4, action='append', metavar=('TRAJ', 'SEED', 'LEVEL', 'LABEL'),
                   help='one panel: trajectory file, eval seed, level, label (repeat for a second panel)')
    p.add_argument('--out', required=True)
    p.add_argument('--speed', type=int, default=20, help='simulated seconds per frame')
    p.add_argument('--fps', type=int, default=15)
    p.add_argument('--cues', action='store_true', help='draw the cloud cues (what a cloud-map agent sees)')
    p.add_argument('--title', default=None)
    p.add_argument('--reserve-agl', type=float, help='mark the tested altitude reserve (m AGL)')
    p.add_argument('--bg-every', type=int, default=1,
                   help='move drifting thermals and clouds every N frames (fewer changed frames, much smaller GIFs)')
    a = p.parse_args()
    panels = [(t, int(sd), lv, lb) for t, sd, lv, lb in a.panel] if a.panel else \
        [(a.a, a.seed, a.level, a.labels[0]), (a.b, a.seed, a.level, a.labels[1])]
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from run import level_cfg
    from thermal_use import thermals_used

    from soaring_rl.envs import SoaringEnv
    eps, tracks, P = [], [], []
    for traj, seed, level, label in panels:
        e = pick(pickle.load(open(traj, 'rb')), seed); t = np.array(e['track'])  # x, y, alt, bank, vz, lift[, field x, y]
        # rebuild the task layout from the seed (trajectory files written before the auto-reset fix
        # stored the next episode's layout)
        env = SoaringEnv(**level_cfg(level)); env.reset(seed=seed)
        assert np.hypot(env.state.x - t[0, 0], env.state.y - t[0, 1]) < 1.0, f'seed {seed} does not match {traj}'
        wps = [(w.x, w.y, w.radius, w.name) for w in env.task.waypoints]
        th = np.array([(h.x, h.y, h.radius, h.strength) for h in env.thermals.thermals], float).reshape(-1, 4)
        allx = np.concatenate([t[:, 0], [w[0] for w in wps]]); ally = np.concatenate([t[:, 1], [w[1] for w in wps]])
        drifting = bool(env.thermal_drift) and t.shape[1] >= 8
        P.append(dict(label=label, wps=wps, th=th, bounds=env.thermals.bounds, drifting=drifting,
                      off=t[:, 0:2] - t[:, 6:8] if drifting else None,
                      cue=np.stack([env.cues.x, env.cues.y, env.cues.s], 1) if a.cues else None,
                      xl=(allx.min() - 3000, allx.max() + 3000), yl=(ally.min() - 3000, ally.max() + 3000)))
        eps.append(e); tracks.append(t)
    # Matched tasks share a map scale so that apparent distance and turn size agree.
    if len(P) == 2 and panels[0][1:3] == panels[1][1:3]:
        for key in ('xl', 'yl'):
            low, high = zip(*(q[key] for q in P))
            for q in P:
                q[key] = min(low), max(high)
    n = len(P)
    T = max(len(t) for t in tracks)
    amax = max(t[:, 2].max() for t in tracks) + 100

    def field_to_ground(xy, off, panel):
        # thermals and clouds drift with the air mass; the field wraps round its bounds
        bx0, by0, bx1, by1 = panel['bounds']; g = xy + off
        primary = np.stack([bx0 + (g[:, 0] - bx0) % (bx1 - bx0), by0 + (g[:, 1] - by0) % (by1 - by0)], 1)
        return (primary[None, :, :] + panel['tiles'][:, None, :]).reshape(-1, 2)

    fig = plt.figure(figsize=(12 if n == 2 else 9, 7.5))
    gs = fig.add_gridspec(2, n, height_ratios=[3, 1.3])
    maps = [fig.add_subplot(gs[0, i]) for i in range(n)]
    alt_ax = fig.add_subplot(gs[1, :])
    lines, dots, texts, alines, th_cols, cue_cols = [], [], [], [], [], []
    for i, ax in enumerate(maps):
        q, wps = P[i], P[i]['wps']; th_arr = q['th']
        # A drifting field repeats beyond the original task box. Draw every copy
        # in view so a flight far downwind still shows the thermals it encountered.
        q['tiles'] = np.zeros((1, 2))
        if q['drifting']:
            x0, y0, x1, y1 = q['bounds']
            w, h = x1 - x0, y1 - y0
            pad = th_arr[:, 2].max() if len(th_arr) else 0.0
            lo = np.floor([(q['xl'][0]-pad-x0)/w, (q['yl'][0]-pad-y0)/h]).astype(int)
            hi = np.floor([(q['xl'][1]+pad-x0)/w, (q['yl'][1]+pad-y0)/h]).astype(int)
            q['tiles'] = np.array([(i*w, j*h) for i in range(lo[0], hi[0]+1) for j in range(lo[1], hi[1]+1)])
        th_rgba = np.zeros((len(th_arr), 4)); th_rgba[:, :3] = matplotlib.colors.to_rgb('#2ca02c')
        th_rgba[:, 3] = np.minimum(0.08 + 0.12 * th_arr[:, 3], 0.4)
        th_col = EllipseCollection(2 * th_arr[:, 2], 2 * th_arr[:, 2], np.zeros(len(th_arr)), units='xy',
                                   offsets=th_arr[:, :2], offset_transform=ax.transData,
                                   facecolors=th_rgba, lw=0, zorder=0)
        ax.add_collection(th_col); th_cols.append(th_col)
        if a.cues:
            cue_cols.append(ax.scatter(q['cue'][:, 0], q['cue'][:, 1], s=3 + 5 * np.clip(q['cue'][:, 2], 0, 4), c='#7f7f7f',
                                       alpha=0.35, lw=0, zorder=1))
        for j, (wx, wy, wr, wn) in enumerate(wps):
            ax.add_patch(Circle((wx, wy), wr, fill=False, ls='--', color='k', lw=1))
            if wn == 'Finish' and np.hypot(wx - wps[0][0], wy - wps[0][1]) < 1:
                continue  # same cylinder as the start, labelled once
            ax.text(wx, wy, 'Start/Finish' if wn == 'Start' else (wn or f'WP{j}'), ha='center', va='center', fontsize=8)
        ax.plot([w[0] for w in wps], [w[1] for w in wps], color='gray', lw=0.6, ls=':')
        xl, yl = q['xl'], q['yl']
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        res = eps[i]['result']
        outcome = 'finished' if res['success'] else ('landed out' if res['crash'] else 'timed out')
        nth = thermals_used(eps[i])[0]
        ax.set_title(f"{q['label']}: {outcome}, progress {max(res['progress'], 0):.0%}, {nth} thermal{'s' * (nth != 1)} used",
                     color=C[i], fontsize=11)
        lines.append(ax.plot([], [], color=C[i], lw=1.4)[0]); dots.append(ax.plot([], [], 'o', color=C[i], ms=6)[0])
        # put the readout in the map corner farthest from the waypoints and the track, so it hides neither
        pts = np.concatenate([np.array([w[:2] for w in wps]), tracks[i][::30, :2]])
        fx = (pts[:, 0] - xl[0]) / (xl[1] - xl[0]); fy = (pts[:, 1] - yl[0]) / (yl[1] - yl[0])
        cx, cy = max([(0.02, 0.98), (0.98, 0.98), (0.02, 0.02), (0.98, 0.02)],
                     key=lambda c: min(np.hypot(c[0] - u, c[1] - v) for u, v in zip(fx, fy)))
        texts.append(ax.text(cx, cy, '', transform=ax.transAxes, va='top' if cy > 0.5 else 'bottom',
                             ha='left' if cx < 0.5 else 'right', fontsize=9, family='monospace',
                             bbox=dict(facecolor='white', alpha=0.8, lw=0)))
        alines.append(alt_ax.plot([], [], color=C[i], lw=1.6, label=q['label'])[0])
    alt_ax.axhline(150, color='r', lw=0.8, ls='--'); alt_ax.text(5, 160, 'landout floor 150 m', color='r', fontsize=8)
    if a.reserve_agl is not None:
        alt_ax.axhline(a.reserve_agl, color='#a76409', lw=1, ls='--', label=f'Reserve {a.reserve_agl:g} m')
    alt_ax.set_xlim(0, T); alt_ax.set_ylim(0, amax); alt_ax.set_xlabel('Time aloft (s)'); alt_ax.set_ylabel('Altitude (m)')
    alt_ax.legend(loc='upper right'); alt_ax.grid(alpha=0.3)
    green = Circle((0, 0), 1, color='#2ca02c', alpha=0.3)
    handles, names = [green], ['thermal (darker = stronger)']
    if a.cues:
        handles.append(plt.Line2D([], [], marker='o', ls='', color='#7f7f7f', alpha=0.5, ms=5))
        names.append('cloud cue: noisy position and strength, some missing, some false')
    if any(q['drifting'] for q in P):
        names[0] += ', drifting with the wind'
    fig.legend(handles, names, loc='lower left', fontsize=8, ncol=2)
    fig.suptitle(textwrap.fill(a.title or f'Same task, thermals and start (eval seed {panels[0][1]})', 95 if n == 2 else 70), fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))  # leave room for the legend under the time axis

    frames = list(range(0, T, a.speed)) + [T] * a.fps  # hold the last frame for a second
    fi = {k: j for j, k in enumerate(frames)}

    def draw(k):
        for i, q in enumerate(P):
            if q['drifting'] and (fi[k] % a.bg_every == 0 or k == frames[-1]):
                off = q['off'][min(k, len(q['off']) - 1)]
                th_cols[i].set_offsets(field_to_ground(q['th'][:, :2], off, q))
                if a.cues:
                    cue_cols[i].set_offsets(field_to_ground(q['cue'][:, :2], off, q))
        for i, t in enumerate(tracks):
            n = min(k + 1, len(t))
            lines[i].set_data(t[:n, 0], t[:n, 1]); dots[i].set_data([t[n - 1, 0]], [t[n - 1, 1]])
            alines[i].set_data(np.arange(n), t[:n, 2])
            climb = np.clip(np.diff(t[:n, 2]), 0, None).sum() if n > 1 else 0.0
            res = eps[i]['result']
            end = 'finished' if res['success'] else ('landed out' if res['crash'] else 'timed out')
            if k >= len(t):
                # Tracks store the state before each action. For a completed flight
                # use the episode summary rather than presenting the penultimate
                # altitude as the terminal altitude.
                readout = (f"{end}\nt aloft {res['flight_time_s']:5.0f} s\n"
                           f"progress {res['progress']:5.0%}\nclimbed {res['total_climb_m']:5.0f} m")
                if 'circle_s' in res:
                    readout += f"\ncircling {res['circle_s']/60:4.0f} min\nmin AGL {res['min_agl']:5.1f} m"
            else:
                readout = (f't aloft {n-1:5d} s\nalt     {t[n-1,2]:5.0f} m\n'
                           f'climb   {t[n-1,4]:+5.1f} m/s\nbank    {np.degrees(t[n-1,3]):+5.0f} deg\n'
                           f'climbed {climb:5.0f} m')
            texts[i].set_text(readout)
        return lines + dots + texts + alines

    FuncAnimation(fig, draw, frames=frames, blit=False).save(a.out, writer=PillowWriter(fps=a.fps), dpi=72)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
