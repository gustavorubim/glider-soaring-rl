"""Task coverage witnessed by actual policies on the same physical starts."""


def witnessed(groups):
    if not groups:
        raise ValueError("empty policy cohort")
    names = list(groups)
    indexed = {n: {(r["condition"], r["seed"]): r for r in rows} for n, rows in groups.items()}
    first = indexed[names[0]]
    if any(
        len(indexed[n]) != len(groups[n])
        or indexed[n].keys() != first.keys()
        or any(indexed[n][k]["fingerprint"] != r["fingerprint"] for k, r in first.items())
        for n in names
    ):
        raise ValueError("different or duplicate physical starts")
    wins = {
        n: {k for k, r in rows.items() if r["outcome"] == "finished"} for n, rows in indexed.items()
    }
    safe = {n: {k for k, r in rows.items() if int(r["safe"])} for n, rows in indexed.items()}
    if any(safe[n] - wins[n] for n in names):
        raise ValueError("reserve finish without completion")
    union = set.union(*wins.values())
    protected = set.union(*safe.values())
    return dict(
        starts=len(first),
        policies=len(names),
        one_or_more_finished=len(union),
        one_or_more_safe_finishes=len(protected),
        unwitnessed=[dict(condition=k[0], seed=k[1]) for k in sorted(first.keys() - union)],
        per_policy={
            n: dict(
                finished=len(wins[n]),
                missed_with_a_witness=len(union - wins[n]),
                reserve_finishes=len(safe[n]),
                missed_with_a_reserve_witness=len(protected - safe[n]),
                only_finish=sum(all(k not in wins[m] for m in names if m != n) for k in wins[n]),
            )
            for n in names
        },
    )
