"""Render the PR 14 performance scorecard from the archived paired episodes."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'docs/flight-review-data'
MEDIA = ROOT / 'docs/media/flight_review'
ARMS = ('base_frozen', 'revised_frozen', 'clean_recipe', 'validation_pick')
NAMES = ('Incumbent\nMain simulator', 'Incumbent\nRevised simulator',
         'Clean retrain\nRevised simulator', 'Warm start¹\nRevised simulator')
CORE = ('boss', 'dens_2', 'dens_1', 'dens_0.5', 'width_250m', 'width_450m',
        'wind_0', 'wind_2', 'wind_4', 'km_50', 'km_100', 'km_200')
STRESS = ('dens_0.25', 'dens_0.12', 'width_100m', 'wind_6', 'km_300')
LABELS = ('Nominal sky', '2 thermals/km²', '1 thermal/km²', '0.5 thermals/km²',
          '250 m radius', '450 m radius', 'Calm', '2 m/s wind', '4 m/s wind',
          '50 km task', '100 km task', '200 km task', '0.25 thermals/km²', '0.12 thermals/km²',
          '100 m radius', '6 m/s wind', '300 km task')


def main():
    with (DATA / 'episodes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    arms = {a: {(r['bucket'], int(r['seed'])): r for r in rows if r['arm'] == a} for a in ARMS}
    keys = set(arms[ARMS[0]])
    if len(keys) != 510 or any(tab.keys() != keys for tab in arms.values()):
        raise ValueError('Expected all four full sweeps on the same 510 tasks')
    buckets = CORE + STRESS
    matrix = np.array([[sum(r['outcome'] == 'finished' for (name, _), r in tab.items() if name == b)
                        for tab in arms.values()] for b in buckets])
    colors = LinearSegmentedColormap.from_list('finishes', ['#f4f7fa', '#a8cddd', '#19627f', '#103b52'])
    fig, ax = plt.subplots(figsize=(8.8, 8.4))
    ax.imshow(matrix, vmin=0, vmax=30, cmap=colors, aspect='auto')
    ax.set_xticks(range(len(ARMS)), NAMES, fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(buckets)), LABELS, fontsize=10)
    ax.tick_params(length=0, pad=8)
    for i, row in enumerate(matrix):
        for j, k in enumerate(row):
            ax.text(j, i, str(k), va='center', ha='center', color='white' if k >= 16 else '#17354a',
                    fontsize=11, fontweight='bold')
    ax.axhline(len(CORE)-0.5, color='white', linewidth=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle('Tasks completed in each flying condition', x=.06, ha='left', y=.985, fontsize=18)
    fig.text(.06, .942, '30 matched flights per row. The five rows below the divider are stress conditions.', fontsize=10)
    fig.text(.06, .022, '¹ Selected on separate validation seeds. Wind speeds are measured at 10 m.', fontsize=9)
    fig.subplots_adjust(left=.23, right=.98, top=.86, bottom=.067)
    fig.savefig(MEDIA/'completion.png', dpi=150)
    plt.close(fig)

    # Match successes to remove the effect of finishing different courses.
    quality_arms = [arms[a] for a in ('revised_frozen', 'validation_pick')]
    common = sorted(k for k in keys if k[0] in CORE and all(t[k]['outcome'] == 'finished' for t in quality_arms))
    if not common:
        raise ValueError('No common completed flights for the quality comparison')
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 3.5))
    palette = ('#496f8b', '#278370')
    speed = [mean(float(t[k]['task_km'])*3600/float(t[k]['seconds']) for k in common) for t in quality_arms]
    climb = [mean(float(t[k]['climb_m'])/float(t[k]['task_km']) for k in common) for t in quality_arms]
    names = ('Frozen incumbent', 'Selected warm start')
    for ax, vals, title in zip(axes, (speed, climb), ('Task speed (km/h)', 'Positive climb (m per course km)')):
        bars = ax.bar(names, vals, color=palette, width=.7)
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=10)
        ax.set_ylim(0, max(vals)*1.22)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, loc='left', fontsize=12)
    fig.suptitle(f'Speed and climb on the {len(common)} core tasks both policies finished', fontsize=15)
    fig.tight_layout()
    fig.savefig(MEDIA/'quality.png', dpi=150)
    plt.close(fig)
    print(f'Common finished core tasks {len(common)}. Task speed {speed}. Climb per km {climb}.')


if __name__ == '__main__':
    main()
