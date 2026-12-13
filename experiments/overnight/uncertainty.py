"""Completion uncertainty, preserving the shared seed of a base course and its weather twin."""

from collections import Counter, defaultdict

import numpy as np


def paired_completion_uncertainty(reference, candidate):
    left = {(r["condition"], r["seed"]): r["outcome"] == "finished" for r in reference}
    right = {(r["condition"], r["seed"]): r["outcome"] == "finished" for r in candidate}
    if left.keys() != right.keys() or len(left) != len(reference) or len(right) != len(candidate):
        raise ValueError("missing or duplicate paired launches")
    if not left:
        raise ValueError("empty comparison")
    seeds = defaultdict(dict)
    for (label, seed), finish in right.items():
        seeds[seed][label] = int(finish) - int(left[label, seed])
    strata = defaultdict(list)
    for twins in seeds.values():
        # Match course families while keeping both weather realizations together.
        strata[tuple(sorted(twins))].append(sum(twins.values()))
    rng = np.random.default_rng(7122026)
    sample = np.zeros(6000)
    pmf = {0: 1}
    delta = 0
    for values in strata.values():
        sample += rng.choice(values, size=(len(sample), len(values)), replace=True).sum(axis=1)
        delta += sum(values)
        for net in values:
            if net:
                next_pmf = Counter()
                for score, count in pmf.items():
                    next_pmf[score - net] += count
                    next_pmf[score + net] += count
                pmf = next_pmf
    return dict(
        delta_percentage_points=100 * delta / len(right),
        paired_bootstrap_ci95_pp=np.percentile(100 * sample / len(right), [2.5, 97.5]).tolist(),
        paired_sign_p=sum(v for k, v in pmf.items() if abs(k) >= abs(delta)) / sum(pmf.values()),
        independent_seeds=len(seeds),
        paired_launches=len(right),
    )
