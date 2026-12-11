#!/usr/bin/env python3
"""README GIFs: the final agent in pairs of skies from the condition sweep (eval_suite output).

Each GIF puts an easier condition (left, a finished flight of typical length) beside a harder one
(right, the flight whose progress is the bucket median, so it shows what usually happens there).
  python experiments/sweep_gifs.py --suite experiments/results/suite_real/final --out docs/media/phase3
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

PAIRS = [  # name, (easy bucket, label), (hard bucket, label)
    ('density', ('dens_2', '2 thermals per km²'), ('dens_0.5', '0.5 per km²')),
    ('width', ('width_250m', '250 m thermals'), ('width_100m', '100 m thermals')),
    ('wind', ('wind_0', 'calm'), ('wind_4', 'wind 4 m/s (about 8 aloft)')),
    ('length', ('km_50', '50 km task'), ('km_300', '300 km task')),
]
SEED0 = {'boss': 39000, 'dens_2': 40000, 'dens_1': 41000, 'dens_0.5': 42000, 'dens_0.25': 43000, 'dens_0.12': 44000,
         'width_100m': 45000, 'width_250m': 46000, 'width_450m': 47000, 'wind_0': 48000, 'wind_2': 49000,
         'wind_4': 50000, 'wind_6': 51000, 'km_50': 52000, 'km_100': 53000, 'km_200': 54000, 'km_300': 55000}


def rows(suite, b):
    return list(csv.DictReader(open(suite / b / 'episodes.csv')))


def typical_finish(rs):
    ok = [r for r in rs if r['success'] == '1']
    if not ok:
        return None
    t = np.median([float(r['flight_time_s']) for r in ok])
    return min(ok, key=lambda r: abs(float(r['flight_time_s']) - t))


def median_flight(rs):
    m = np.median([float(r['progress']) for r in rs])
    return min(rs, key=lambda r: abs(float(r['progress']) - m))


def gif(panels, title, out, frames=120):
    T = max(float(r['flight_time_s']) for _, r, _ in panels)
    raw = out.with_suffix('.raw.gif')
    cmd = [sys.executable, str(Path(__file__).parent / 'gif.py'), '--cues', '--title', title, '--out', str(raw),
           '--speed', str(max(10, int(np.ceil(T / frames)))), '--fps', '8', '--bg-every', '6']
    for (b, r, label) in panels:
        cmd += ['--panel', str(SUITE / b / 'trajectories.pkl'), r['eval_seed'], f'test:{b}', label]
    subprocess.run(cmd, check=True)
    # matplotlib writes large GIFs; a 64-colour palette at 720 px wide cuts them about tenfold
    vf = 'scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(raw), '-vf', vf, str(out)], check=True)
    raw.unlink()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--suite', required=True); p.add_argument('--out', required=True)
    p.add_argument('--only', nargs='*'); a = p.parse_args()
    SUITE, out = Path(a.suite), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.only or 'boss' in a.only:
        r = typical_finish(rows(SUITE, 'boss'))
        gif([('boss', r, 'Realistic sky')], 'Final agent in the realistic sky: 150 m thermals, about 2 per km², '
            'sensing only vario, cloud cues and a rough wind estimate', out / 'boss.gif')
    for name, (eb, el), (hb, hl) in PAIRS:
        if a.only and name not in a.only:
            continue
        e, h = typical_finish(rows(SUITE, eb)), median_flight(rows(SUITE, hb))
        gif([(eb, e, el), (hb, h, hl)], f'Final agent, {name}: a typical finished flight (left) and the median flight (right)',
            out / f'{name}.gif')
