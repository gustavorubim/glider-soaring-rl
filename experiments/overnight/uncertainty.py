"""Uncertainty on paired flights, keeping both weather versions of a course together."""

from collections import Counter, defaultdict

import numpy as np


def paired_completion_uncertainty(reference, candidate):
    left = {(r["condition"], r["seed"]): r for r in reference}
    right = {(r["condition"], r["seed"]): r for r in candidate}
    if left.keys() != right.keys() or len(left) != len(reference) or len(right) != len(candidate):
        raise ValueError("missing or duplicate paired launches")
    if not left:
        raise ValueError("empty comparison")
    full = "score_time" in reference[0]
    seeds = defaultdict(dict)
    for key, b in right.items():
        a = left[key]
        a_fin, b_fin = a["outcome"] == "finished", b["outcome"] == "finished"
        values = [int(b_fin) - int(a_fin)]
        if full:
            both = a_fin and b_fin
            values.extend(
                (
                    int(both),
                    float(b["seconds"]) / float(a["seconds"]) if both else 0.0,
                    (float(b["circle_s"]) - float(a["circle_s"])) / 60 if both else 0.0,
                    float(b["score_time"]) - float(a["score_time"]),
                    float(b["low_s"]) - float(a["low_s"]),
                    int(b["safe"]) - int(a["safe"]),
                    (float(b["score_time"]) if int(b["safe"]) else 1.0)
                    - (float(a["score_time"]) if int(a["safe"]) else 1.0),
                )
            )
        label, seed = key
        seeds[seed][label] = values
    strata = defaultdict(list)
    for twins in seeds.values():
        strata[tuple(sorted(twins))].append(np.sum(list(twins.values()), axis=0))
    rng = np.random.default_rng(7122026)
    sample = np.zeros((6000, 8 if full else 1))
    pmf = {0: 1}
    delta = 0
    for clusters in strata.values():
        values = np.asarray(clusters)
        ix = rng.integers(len(values), size=(len(sample), len(values)))
        sample += values[ix].sum(axis=1)
        for value in values[:, 0]:
            net = int(value)
            delta += net
            if net:
                next_pmf = Counter()
                for score, count in pmf.items():
                    next_pmf[score - net] += count
                    next_pmf[score + net] += count
                pmf = next_pmf

    def interval(data):
        return np.percentile(data, [2.5, 97.5]).tolist() if len(data) else None

    result = dict(
        delta_percentage_points=100 * delta / len(right),
        paired_bootstrap_ci95_pp=interval(100 * sample[:, 0] / len(right)),
        paired_sign_p=sum(v for k, v in pmf.items() if abs(k) >= abs(delta)) / sum(pmf.values()),
        independent_seeds=len(seeds),
        paired_launches=len(right),
    )
    if full:
        # Success-only metrics divide by the resampled number of shared finishes.
        # The deadline, low exposure and reserve outcomes use every original launch.
        common = sample[sample[:, 1] > 0]
        result["flight_bootstrap_ci95"] = dict(
            shared_elapsed_ratio=interval(common[:, 2] / common[:, 1]),
            shared_circling_delta_min=interval(common[:, 3] / common[:, 1]),
            all_launch_deadline_cost_delta=interval(sample[:, 4] / len(right)),
            all_launch_low_seconds_delta=interval(sample[:, 5] / len(right)),
            all_launch_reserve_finish_delta_pp=interval(100 * sample[:, 6] / len(right)),
            reserve_deadline_cost_delta=interval(sample[:, 7] / len(right)),
        )
    return result
