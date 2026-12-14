"""Fit the forecast on development dates and freeze the planner without looking at test outcomes."""

import json
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
from horizon import DISTANCES, center, power
from horizon_plan import features, logistic, predictors
from scipy.ndimage import uniform_filter
from scipy.special import expit
from season import plan
from venture_weather import DOC, ROOT

OLD = ROOT / "docs/horizon"
MODES = ("v1", "solar_terrain", "satellite", "v2")


@lru_cache(1)
def inventory():
    data = json.loads((DOC / "inventory.json").read_text())
    out = {}
    for r in data:
        if r["status"] != "ok":
            continue
        cutoff = r["13"]["issue"] + 14400
        if (
            max(r["13"]["receipt"], r["extra"]["receipt"]) > cutoff
            or r["16"]["issue"] != cutoff - 3600
        ):
            raise ValueError("Noncausal weather inputs")
        if r["coverage"] and not r["satellite"]["end"] <= r["satellite"]["receipt"] <= cutoff:
            raise ValueError("Late cloud mask")
        if r["day"] in out:
            raise ValueError("Duplicate date")
        out[r["day"]] = r
    return out


@lru_cache(5)
def load_grid(name):
    with np.load(DOC / f"{name}.npz") as block:
        days = block["days"].tolist()
        if days != list(inventory()):
            raise ValueError("Grid calendar mismatch")
        scale = {
            "forecast": [100, 100, 1, 10, 10],
            "verification": [100, 100, 1, 10, 10],
            "solar": 1000,
            "cloud": 100,
        }.get(name, 1)
        rows = block["grid"] / scale
    if not np.isfinite(rows).all():
        raise ValueError("Missing weather")
    return dict(zip(days, rows, strict=True))


def dates(split):
    return [d for d, r in inventory().items() if r["split"] == split]


def offer(d):
    return plan(d, inventory()[d]["split"], center(load_grid("forecast")[d]))


def extras(d):
    grid = load_grid("forecast")[d]
    sun = load_grid("solar")[d][:, None, None]
    height = load_grid("terrain")[d] / 100
    mask = load_grid("cloud")[d]
    valid = mask >= 0
    cloud = grid[..., 3] / 100
    observed = np.where(valid, mask, cloud[0])
    weight = np.exp(-np.arange(7)[:, None, None] / 2)
    # Observed local cloud anomaly fades toward the early forecast.
    anomaly = (observed - cloud[0]) * weight
    slope = height - uniform_filter(height, size=3)
    return [sun, sun * (1 - cloud), height, sun * height, slope], [
        anomaly,
        uniform_filter(anomaly, size=(1, 3, 3)),
        sun * anomaly,
        weight * valid,
    ]


def design(d, mode):
    x = predictors(load_grid("forecast")[d])
    if mode == "v1":
        return x
    terrain, cloud = extras(d)
    extra = (terrain if mode != "satellite" else []) + (cloud if mode != "solar_terrain" else [])
    return np.concatenate(
        [x, np.stack([np.broadcast_to(v, x.shape[:3]) for v in extra], axis=-1)], axis=-1
    )


def truth(d):
    return power(load_grid("verification")[d])


def spatial_fit(mode):
    n = design(dates("train")[0], mode).shape[-1]
    a = np.eye(n) * 0.025
    b = a[:, 1].copy()
    for d in dates("train"):
        x = design(d, mode).reshape(-1, n)
        y = truth(d).ravel()
        a += x.T @ x / len(y)
        b += x.T @ y / len(y)
    return np.linalg.solve(a, b).tolist()


def field(d, mode, model):
    return np.maximum(0, design(d, mode) @ model["coeff"][mode])


def learn():
    model = {"coeff": {m: spatial_fit(m) for m in MODES}, "radius": {}}
    v1 = json.loads((OLD / "model.json").read_text())
    np.testing.assert_allclose(v1["beta"], model["coeff"]["v1"], atol=1e-7)
    for m in MODES:
        errors = np.array([np.abs(field(d, m, model) - truth(d)) for d in dates("validation")])
        model["radius"][m] = np.quantile(errors, 0.8, axis=(0, 2, 3)).tolist()
    df = pd.read_csv(OLD / "train.csv", dtype={"day": str})
    assert set(df.day) == set(dates("train")) and len(df) == 140
    rows = []
    for r in df.itertuples():
        p = replace(offer(r.day), km=r.declared)
        rows.append(features(p, load_grid("forecast")[r.day], field(r.day, "v2", model)))
    x = np.array(rows)
    keep = df.finish.to_numpy().astype(bool)
    model["v1"] = {k: v1[k] for k in ("complete", "reserve")}
    model["v2"] = {
        "complete": logistic(x, df.finish.to_numpy()).tolist(),
        "reserve": logistic(x[keep], df.safe.to_numpy()[keep]).tolist(),
    }
    return model


def scenarios(d, model, m):
    p = offer(d)
    idx = field(d, m, model)
    if m == "v2":
        idx = np.maximum(0, idx - 0.5 * np.array(model["radius"][m])[:, None, None])
    for k in DISTANCES:
        if k > 38 * (p.close - p.hour):
            continue
        x = features(replace(p, km=k), load_grid("forecast")[d], idx)
        prob = float(expit(x @ model[m]["complete"]))
        reserve = prob * float(expit(x @ model[m]["reserve"]))
        yield dict(
            day=d,
            mode=m,
            km=k,
            finish_p=prob,
            reserve_p=reserve,
            score=k * prob - 45 * (1 - prob) - 20 * (prob - reserve),
        )


def evaluate_weather(model):
    rows = []
    for d in dates("test"):
        for m in MODES:
            err = field(d, m, model) - truth(d)
            r = np.array(model["radius"][m])[:, None, None]
            rows.append(
                dict(
                    day=d,
                    mode=m,
                    mae=abs(err).mean(),
                    mse=(err**2).mean(),
                    coverage=(abs(err) <= r).mean(),
                    width=2 * r.mean(),
                    bias=err.mean(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(DOC / "weather.csv", index=False)
    print(df.groupby("mode").mean(numeric_only=True))


def main():
    model = learn()
    plans = []
    options = []
    for d in inventory():
        p = offer(d)
        row = dict(day=d, split=inventory()[d]["split"], launch=int(bool(p)))
        if p:
            row.update(hour=p.hour, close=p.close, points=p.points)
            for m in ("v1", "v2"):
                outcomes = list(scenarios(d, model, m))
                row[m] = max(outcomes, key=lambda x: (x["score"], -x["km"]))["km"]
                options.extend(outcomes)
        plans.append(row)
    for key, values in (("model", model), ("schedule", plans)):
        f = DOC / f"{key}.json"
        if f.exists() and json.loads(f.read_text()) != values:
            raise ValueError("Frozen declarations changed")
        f.write_text(json.dumps(values, indent=2) + "\n")
    pd.DataFrame(options).to_csv(DOC / "options.csv", index=False)
    df = pd.DataFrame(plans)
    df.to_csv(DOC / "offers.csv", index=False)
    print(
        df.groupby("split").agg(
            offers=("day", "size"),
            launched=("launch", "sum"),
            old=("v1", "mean"),
            new=("v2", "mean"),
        )
    )
    print(pd.crosstab(df[df.split == "test"].v1, df[df.split == "test"].v2))
    evaluate_weather(model)


if __name__ == "__main__":
    main()
