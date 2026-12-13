"""Distinguish low successful flights, rescues and shared-finish clearance regressions."""

from statistics import mean


def low_intervals(times, altitudes, reserve=300.0):
    if len(times) != len(altitudes) or len(times) < 2:
        raise ValueError("expected aligned time and altitude samples")
    result = []
    start = None
    for i in range(1, len(times)):
        if times[i] <= times[i - 1]:
            raise ValueError("time is not increasing")
        if altitudes[i] < reserve and start is None:
            start = float(times[i - 1])
        elif altitudes[i] >= reserve and start is not None:
            result.append((start, float(times[i - 1])))
            start = None
    if start is not None:
        result.append((start, float(times[-1])))
    return result


def profile(rows):
    completed = [r for r in rows if r["outcome"] == "finished"]
    low = [float(r["low_s"]) for r in completed]
    worst = max(completed, key=lambda r: float(r["low_s"]), default=None)
    return dict(
        starts=len(rows),
        starts_below_reserve=sum(float(r["low_s"]) > 0 for r in rows),
        finishes=len(completed),
        finishes_below_reserve=sum(x > 0 for x in low),
        finishes_over_one_minute_low=sum(x > 60 for x in low),
        finishes_over_five_minutes_low=sum(x > 300 for x in low),
        mean_low_s_on_finishes=mean(low) if low else None,
        max_low_s_on_finish=max(low) if low else None,
        worst_low_finish=dict(
            condition=worst["condition"], seed=worst["seed"], min_agl_m=float(worst["min_alt"])
        )
        if worst and max(low) > 0
        else None,
    )


def paired_profile(reference, candidate):
    left = {(r["condition"], r["seed"]): r for r in reference}
    right = {(r["condition"], r["seed"]): r for r in candidate}
    if (
        left.keys() != right.keys()
        or len(left) != len(reference)
        or len(right) != len(candidate)
        or any(left[k]["fingerprint"] != right[k]["fingerprint"] for k in left)
    ):
        raise ValueError("unmatched flight clearance")
    shared = [
        (left[k], b) for k, b in right.items() if left[k]["outcome"] == b["outcome"] == "finished"
    ]
    rescues = [
        b
        for k, b in right.items()
        if left[k]["outcome"] != "finished" and b["outcome"] == "finished"
    ]
    changes = [float(b["low_s"]) - float(a["low_s"]) for a, b in shared]
    return dict(
        shared=len(shared),
        new_breaches=sum(int(a["safe"]) and not int(b["safe"]) for a, b in shared),
        recovered_reserve=sum(int(b["safe"]) and not int(a["safe"]) for a, b in shared),
        shared_mean_low_s_delta=mean(changes) if changes else None,
        shared_largest_low_s_increase=max(changes) if changes else None,
        rescued=len(rescues),
        rescued_after_breach=sum(not int(b["safe"]) for b in rescues),
    )
