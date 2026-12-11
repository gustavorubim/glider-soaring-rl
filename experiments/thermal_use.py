"""Count distinct thermals used per flight from eval trajectories (trajectories.pkl).

A thermal counts as used when the glider spends >= MIN_S seconds circling in it
(bank > 15 deg, climb > 0.3 m/s, within 1.5 radii of its centre) and gains >= MIN_GAIN m there.
"""
import argparse
import json
import pickle

import numpy as np

BANK, VZ = np.deg2rad(15), 0.3


def thermals_used(ep, min_s=30, min_gain=50.0):
    tr = np.asarray(ep['track'], dtype=float); th = np.asarray([t[:3] for t in ep['thermals']], dtype=float)
    if len(th) == 0: return 0, []
    circ = (np.abs(tr[:, 3]) > BANK) & (tr[:, 4] > VZ)
    # positions in the thermal field's frame (columns 6-7, when thermals drift), else on the ground
    pts = tr[:, 6:8] if tr.shape[1] >= 8 else tr[:, :2]
    from scipy.spatial import cKDTree
    dist, near = cKDTree(th[:, :2]).query(pts)
    inside = dist < 1.5 * th[near, 2]
    used = []
    for k in np.unique(near[circ & inside]):
        m = circ & inside & (near == k)
        if m.sum() < min_s: continue
        idx = np.where(near == k)[0]; gain = tr[idx, 2].max() - tr[idx[0], 2]
        if gain >= min_gain: used.append(dict(thermal=int(k), circling_s=int(m.sum()), gain_m=round(float(gain), 1)))
    return len(used), used


def main():
    p = argparse.ArgumentParser(); p.add_argument('pkls', nargs='+'); p.add_argument('--out'); a = p.parse_args()
    out = {}
    for f in p.parse_args().pkls:
        eps = pickle.load(open(f, 'rb')); rows = []
        for ep in eps:
            n, _ = thermals_used(ep); r = ep['result']
            rows.append(dict(seed=ep['eval_seed'], success=r['success'], n_thermals=n, climb=r['total_climb_m']))
        fin = [r['n_thermals'] for r in rows if r['success']]
        s = dict(n=len(rows), finished=len(fin), thermals_all_mean=float(np.mean([r['n_thermals'] for r in rows])),
                 thermals_finished_mean=float(np.mean(fin)) if fin else None,
                 thermals_finished_hist={int(k): int(v) for k, v in zip(*np.unique(fin, return_counts=True))} if fin else {})
        out[f] = s; print(f, json.dumps(s))
    if a.out: json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
