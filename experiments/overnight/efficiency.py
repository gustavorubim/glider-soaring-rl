"""Paired flight efficiency among tasks both pilots actually complete."""

from statistics import mean, median


def shared_efficiency(reference, candidate):
    """Aggregate within-course differences; outcomes on all starts are scored separately."""

    def index(rows):
        indexed = {(r["condition"], r["seed"]): r for r in rows}
        if len(indexed) != len(rows):
            raise ValueError("duplicate paired flight")
        return indexed

    left, right = index(reference), index(candidate)
    if left.keys() != right.keys():
        raise ValueError("incomplete paired flight set")
    deltas = []
    elapsed_ratios = []
    for k, a in left.items():
        b = right[k]
        if a["fingerprint"] != b["fingerprint"]:
            raise ValueError("course or weather differs between pilots")
        if a["outcome"] != "finished" or b["outcome"] != "finished":
            continue

        def flight(row):
            seconds = float(row["seconds"])
            return (
                seconds / 60,
                float(row["circle_s"]) / 60,
                100 * float(row["straight_s"]) / seconds,
                3600 * float(row["km"]) / seconds,
                float(row["path_km"]),
                float(row["min_alt"]),
            )

        deltas.append([y - x for x, y in zip(flight(a), flight(b), strict=True)])
        elapsed_ratios.append(float(b["seconds"]) / float(a["seconds"]))
    fields = (
        "elapsed_min_delta",
        "circling_min_delta",
        "straight_share_delta_pp",
        "course_speed_delta_kmh",
        "flown_km_delta",
        "minimum_alt_delta_m",
    )
    return dict(
        common_finishes=len(deltas),
        faster=sum(ratio < 1 for ratio in elapsed_ratios),
        tied=sum(ratio == 1 for ratio in elapsed_ratios),
        slower=sum(ratio > 1 for ratio in elapsed_ratios),
        median_elapsed_ratio=median(elapsed_ratios) if elapsed_ratios else None,
        **{k: mean(d[i] for d in deltas) if deltas else None for i, k in enumerate(fields)},
    )
