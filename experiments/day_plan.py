"""Declare before launch. Fit only on development flights, never on held-out outcomes."""

import json
import math

import numpy as np
import pandas as pd
from day_world import REPORT, forecast, offers, shape
from scipy.optimize import minimize
from scipy.special import expit


def features(case):
    u, v, z, c, q = forecast(case)
    return np.array(
        [
            1,
            (z - 1400) / 350,
            (q - 350) / 100,
            c,
            math.hypot(u, v) / 5,
            shape(case) - 2,
            case[3] - 18,
            (case[4] - 33) / 27,
        ]
    )


def fit(cases, labels):
    if any(c[0] != "development" for c in cases):
        raise ValueError("training dates only")
    x = np.stack([features(c) for c in cases])
    y = np.asarray(labels)

    def objective(b):
        logits = x @ b
        return (np.logaddexp(0, logits) - y * logits).sum() + 2 * np.square(b[1:]).sum()

    res = minimize(objective, np.zeros(x.shape[1]), method="BFGS", tol=1e-5)
    if not res.success:
        raise ArithmeticError(res.message)
    return res.x


def declare(cases, beta, floor):
    eligible = [(float(expit(features(c) @ beta)), c) for c in cases]
    ok = [(p, c) for p, c in eligible if p >= floor]
    return max(ok, key=lambda pair: pair[0] * pair[1][4], default=(None, None))


def plan():
    data = pd.read_csv(REPORT / "controls.csv")
    baseline = data[data.arm == "auto"].set_index(["seed", "hour", "distance"])

    def record(c):
        return baseline.loc[c[2:]]

    train = list(offers("development"))
    beta = fit(train, [record(c).finish for c in train])
    (REPORT / "coefficients.json").write_text(json.dumps(beta.tolist(), indent=2) + "\n")
    out = []
    predictions = []
    for split in ("validation", "test"):
        launches = {}
        for c in offers(split):
            launches.setdefault(c[2], []).append(c)
            pred = float(expit(features(c) @ beta))
            predictions.append(
                dict(
                    split=split,
                    day=c[1],
                    seed=c[2],
                    hour=c[3],
                    distance=c[4],
                    p=pred,
                    finish=record(c).finish,
                    brier=(pred - record(c).finish) ** 2,
                )
            )
        for seed, cases in launches.items():
            choices = dict(
                long=cases[0],
                short=cases[1],
                late_long=cases[2],
                late_short=cases[3],
                distance=declare(cases, beta, 0)[1],
                selective=declare(cases, beta, 0.75)[1],
                cautious=declare(cases, beta, 0.90)[1],
            )
            for method, c in choices.items():
                row = dict(
                    split=split,
                    seed=seed,
                    day=cases[0][1],
                    method=method,
                    launch=int(c is not None),
                    hour=None,
                    distance=0,
                    finish=0,
                    safe=0,
                    credited=0.0,
                    floor=0,
                    timeout=0,
                )
                if c:
                    r = record(c)
                    row.update(
                        hour=c[3],
                        distance=c[4],
                        finish=r.finish,
                        safe=r.safe,
                        credited=c[4] * r.finish,
                        floor=int(r.outcome == "landed_out"),
                        timeout=int(r.outcome == "timeout"),
                    )
                out.append(row)
    pd.DataFrame(predictions).to_csv(REPORT / "predictions.csv", index=False)
    df = pd.DataFrame(out)
    df.to_csv(REPORT / "decisions.csv", index=False)
    totals = df.groupby(["split", "method"]).agg(
        offers=("seed", "size"),
        launch=("launch", "sum"),
        finishes=("finish", "sum"),
        reserve=("safe", "sum"),
        floor=("floor", "sum"),
        timeout=("timeout", "sum"),
        delays=("hour", lambda x: (x == 19).sum()),
        short=("distance", lambda x: (x == 33).sum()),
        km=("credited", "mean"),
    )
    totals.to_csv(REPORT / "plans.csv")
    print(totals.to_string())
    print(pd.DataFrame(predictions).groupby("split")[["p", "finish", "brier"]].mean())


if __name__ == "__main__":
    plan()
