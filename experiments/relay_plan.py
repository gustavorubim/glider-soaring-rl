"""Select a preflight rule entirely on 2023 development flights."""

import json

import numpy as np
import pandas as pd
from altair_score import REFS
from relay_score import DOC, ROOT, tasks
from stride_plan import inputs


def ridge(x, y, penalty):
    p = np.eye(x.shape[1]) * penalty
    p[0, 0] = 0
    return np.linalg.solve(x.T @ x + p, x.T @ y)


def fit():
    rows = pd.concat(
        [pd.read_csv(ROOT / f"docs/stride/{k}_fit.csv", dtype={"day": str}) for k in ("ref", "new")]
    )
    rows = rows[rows.name.isin(REFS)]

    def target(col):
        return rows.pivot(index=["day", "declared"], columns="name", values=col)[list(REFS)]

    f = target("finish")
    assert f.shape == (105, 4) and all(d.startswith("2023") for d, k in f.index)
    x = np.array([inputs(d, int(k)) for d, k in f.index])
    days = f.index.get_level_values(0)
    reserve = target("safe").to_numpy()
    y = f.to_numpy()
    scores = []
    for penalty in (1, 10, 100, 1000):
        for weight in (0.0, 0.5, 1.0):
            label = y + weight * reserve
            chosen = np.zeros(len(y), int)
            for d in days.unique():
                keep = days != d
                chosen[~keep] = (x[~keep] @ ridge(x[keep], label[keep], penalty)).argmax(axis=1)
            ix = np.arange(len(y)), chosen
            a, b = int(y[ix].sum()), int(reserve[ix].sum())
            scores.append(
                dict(penalty=penalty, weight=weight, finish=a, safe=b, utility=a + 0.5 * b)
            )
    best = max(scores, key=lambda v: v["utility"])
    coeff = ridge(x, y + best["weight"] * reserve, best["penalty"])
    return dict(scores=scores, selected=best, coeff=coeff.tolist())


def choices(m):
    return {d: REFS[(inputs(d, k) @ np.array(m["coeff"])).argmax()] for _, d, _, k in tasks()}


if __name__ == "__main__":
    m = fit()
    m["choices"] = choices(m)
    print(m["selected"], pd.Series(m["choices"]).value_counts())
    (DOC / "plan.json").write_text(json.dumps(m, indent=2) + "\n")
