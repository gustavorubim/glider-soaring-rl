"""Local soaring forecast postprocessor and preflight distance policy. No in-flight actions."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
from cockpit_train import digest
from horizon import DISTANCES, DOC, available, corridor, grids, offers, power, sample
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from scipy.special import expit


def predictors(grid):
    conv = power(grid)
    smooth = uniform_filter(conv, size=(1, 3, 3))
    trend = np.gradient(smooth, axis=0)
    u, v, z, c, q = np.moveaxis(grid, -1, 0)
    hour = np.broadcast_to(np.linspace(-1, 1, len(grid))[:, None, None], conv.shape)
    return np.stack(
        [
            np.ones_like(conv),
            conv,
            smooth,
            trend,
            hour,
            z / 1500,
            c / 100,
            q / 300,
            np.hypot(u, v) / 6,
            hour * conv,
        ],
        axis=-1,
    )


def regional(grid, beta):
    return np.maximum(0, predictors(grid) @ beta)


def fit_forecast():
    # One equal-size block per development date, with shrinkage toward the uncorrected field.
    raw = np.zeros(10)
    raw[1] = 1
    xx = np.eye(10) * 0.025
    xy = 0.025 * raw
    for day, _ in available("train"):
        x = predictors(grids("forecast")[day]).reshape(-1, 10)
        y = power(grids("verification")[day]).ravel()
        xx += x.T @ x / len(y)
        xy += x.T @ y / len(y)
    return np.linalg.solve(xx, xy)


def features(p, grid, corrected):
    hour, x, y, unit = corridor(p)
    u = sample(grid[..., 0], hour, x, y)
    v = sample(grid[..., 1], hour, x, y)
    head = np.maximum(0, -(u * unit[:, 0] + v * unit[:, 1]))
    value = sample(corrected, hour, x, y)
    return np.array(
        [
            1,
            (p.km - 60) / 30,
            (value.mean() - 0.8) / 0.25,
            (np.quantile(value, 0.2) - 0.7) / 0.25,
            (value[-1] - value[0]) / 0.4,
            (head.mean() - 2) / 2,
            (np.hypot(u, v).mean() - 5) / 3,
            (grid[p.hour - 17, 10, 10, 2] - 1400) / 600,
            (p.close - p.hour - p.km / 38) / 2,
        ]
    )


def logistic(x, y):
    # Distance cannot increase odds with the remaining covariates fixed.
    def objective(b):
        a = x @ b
        penalty = np.r_[0.4, np.full(x.shape[1] - 1, 4.0)]
        return (np.logaddexp(0, a) - y * a).sum() + 0.5 * (penalty * b * b).sum(), x.T @ (
            expit(a) - y
        ) + penalty * b

    bounds = [(None, None), (None, 0)] + [(None, None)] * (x.shape[1] - 2)
    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, bounds=bounds, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def fit():
    beta = fit_forecast()
    df = pd.read_csv(DOC / "train.csv", dtype={"day": str})
    assert set(zip(df.day, df.declared, strict=True)) == {
        (d, k) for d, _ in available("train") for k in DISTANCES
    }
    assert len(df) == len(available("train")) * len(DISTANCES)
    x = []
    for r in df.itertuples():
        p = replace(offers()[r.day][1], km=r.declared)
        grid = grids("forecast")[r.day]
        x.append(features(p, grid, regional(grid, beta)))
    x = np.array(x)
    complete = logistic(x, df.finish.to_numpy())
    success = df.finish.to_numpy().astype(bool)
    reserve = logistic(x[success], df.safe.to_numpy()[success])
    return dict(
        beta=beta.tolist(),
        complete=complete.tolist(),
        reserve=reserve.tolist(),
        constant=(1 + int(df.finish.sum())) / (2 + len(df)),
        sources={k: digest(DOC / k) for k in ("train.csv", "forecast.npz", "verification.npz")},
    )


def predict(p, grid, model):
    field = regional(grid, model["beta"])
    x = features(p, grid, field)
    finish = float(expit(x @ model["complete"]))
    safe = finish * float(expit(x @ model["reserve"]))
    # Distance credit minus fixed kilometre-equivalent costs for failures and low finishes.
    utility = p.km * finish - 45 * (1 - finish) - 20 * (finish - safe)
    return dict(
        day=p.day,
        km=p.km,
        finish_p=finish,
        reserve_p=safe,
        utility=utility,
        mean_index=x[2] * 0.25 + 0.8,
        lower_index=x[3] * 0.25 + 0.7,
    )


def choose_distance(p, grid, model):
    candidates = [
        predict(replace(p, km=k), grid, model) for k in DISTANCES if k <= 38 * (p.close - p.hour)
    ]
    return max(candidates, key=lambda z: (z["utility"], -z["km"]))["km"]


def verify(model):
    rows = []
    for d, (split, p) in offers().items():
        if split == "train":
            continue
        a = grids("forecast")[d]
        truth = power(grids("verification")[d])
        for name, pred in [
            ("snapshot", power(a)[0]),
            ("raw", power(a)),
            ("regional", regional(a, model["beta"])),
        ]:
            error = pred - truth
            rows.append(
                dict(
                    day=d,
                    split=split,
                    model=name,
                    mae=abs(error).mean(),
                    mse=(error**2).mean(),
                    bias=error.mean(),
                    accepted=int(p is not None),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(DOC / "weather-scores.csv", index=False)
    print(df.groupby(["split", "model"])[["mae", "mse", "bias"]].mean())


def main():
    model = fit()
    rows = []
    schedule = {}
    options = []
    for day, (split, p) in offers().items():
        row = dict(day=day, split=split, launch=int(bool(p)))
        if p:
            grid = grids("forecast")[day]
            k = choose_distance(p, grid, model)
            row.update(hour=p.hour, close=p.close, points=p.points, previous=p.km, regional=k)
            for km in sorted({*DISTANCES, p.km}):
                options.append(
                    dict(
                        split=split,
                        allowed=int(km in DISTANCES and km <= 38 * (p.close - p.hour)),
                        **predict(replace(p, km=km), grid, model),
                    )
                )
            if split == "test":
                schedule[day] = k
        rows.append(row)
    for name, data in [("model", model), ("schedule", schedule)]:
        path = DOC / f"{name}.json"
        if path.exists() and json.loads(path.read_text()) != data:
            raise ValueError(f"Frozen {name} changed")
        path.write_text(json.dumps(data, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(DOC / "offers.csv", index=False)
    pd.DataFrame(options).to_csv(DOC / "predictions.csv", index=False)
    print(
        pd.DataFrame(rows)
        .groupby("split")
        .agg(
            available=("day", "size"),
            launch=("launch", "sum"),
            mean_old=("previous", "mean"),
            mean_new=("regional", "mean"),
        )
    )
    print(pd.Series(schedule).value_counts())
    verify(model)


if __name__ == "__main__":
    main()
