#!/usr/bin/env python3
"""Summarize the three matched arms, failing closed on unpaired episodes."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ARMS = ('init', 'control', 'longmix')
CONDITIONS = ('task_km', 'density', 'reference_wind_mps', 'radius_m')


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def pairing(records):
    keyed = [{(r['bucket'], int(r['seed'])): r for r in arm} for arm in records]
    if any(not k or len(k) != len(a) for k, a in zip(keyed, records)):
        raise ValueError('missing or duplicate seeds')
    if any(k.keys() != keyed[0].keys() for k in keyed):
        raise ValueError('bucket/seed sets do not match')
    for key in keyed[0]:
        a = [tuple(k[key][c] for c in CONDITIONS) for k in keyed]
        if any(v != a[0] for v in a[1:]):
            raise ValueError(f'scenario mismatch on {key}')
    return keyed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    opts = parser.parse_args()
    k = pairing([rows(opts.out / f'eval-{a}' / 'episodes.csv') for a in ARMS])
    buckets = list(dict.fromkeys(b for b, _ in k[0]))
    report = {}
    for b in (*buckets, 'overall'):
        report[b] = {}
        for a, tab in zip(ARMS, k):
            r = [row for (name, _), row in tab.items() if b in (name, 'overall')]
            report[b][a] = dict(n=len(r), outcomes=Counter(row['outcome'] for row in r),
                                progress=round(mean(float(row['progress']) for row in r), 4))
        pairs = [(v['outcome'] == 'finished', k[2][key]['outcome'] == 'finished')
                 for key, v in k[1].items() if b in (key[0], 'overall')]
        report[b]['discordant_control_only_mix_only'] = [pairs.count((True, False)), pairs.count((False, True))]
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
