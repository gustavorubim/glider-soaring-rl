"""Pilot-specific distance choice using development dates and preflight weather alone."""

import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from cockpit_train import digest
from horizon_plan import features, logistic
from scipy.special import expit
from stride_score import DOC, NAMES, OLD, ROOT, calendar, read
from venture_plan import field, load_grid, offer

OPTIONS = (40, 60, 80)
DRAWS = 100
SEED = 438000000


@lru_cache(None)
def forecast(day):
    model = json.loads((OLD / "model.json").read_text())
    idx = field(day, "v2", model)
    return idx, np.asarray(model["radius"]["v2"])[:, None, None]


@lru_cache(None)
def inputs(day, km, shock=0.0):
    idx, radius = forecast(day)
    p = replace(offer(day), km=km)
    return features(p, load_grid("forecast")[day], np.maximum(0, idx + shock * radius))


def fit(df):
    days = [r["day"] for r in calendar("train")]
    assert len(days) == 35 and set(df.day) == set(days)
    assert len(df) == len(days) * len(OPTIONS) * len(NAMES)
    order = pd.MultiIndex.from_product([days, OPTIONS], names=["day", "declared"])
    x = np.array([inputs(d, k) for d, k in order])
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(days), size=(DRAWS, len(days)))
    # One uncertainty shift per resample, shared across hourly cells and route options.
    # Approximate the validation absolute-error 80th percentile as 1.28 sigmas.
    shocks = rng.standard_normal(DRAWS) / 1.28155
    models = {}
    for n in NAMES:
        rows = df[df.name == n].set_index(["day", "declared"]).loc[order]
        assert len(rows) == len(order) and rows.index.equals(order)
        y = rows.finish.to_numpy()
        z = rows.safe.to_numpy()
        fits = []
        for sample in samples:
            pos = (sample[:, None] * len(OPTIONS) + np.arange(len(OPTIONS))).ravel()
            success = pos[y[pos] == 1]
            fits.append([logistic(x[pos], y[pos]), logistic(x[success], z[success])])
        models[n] = np.array(fits).tolist()
    return dict(shocks=shocks.tolist(), coeff=models)


def options(day, model):
    p = offer(day)
    for km in OPTIONS:
        if km > 38 * (p.close - p.hour):
            continue
        x = np.array([inputs(day, km, t) for t in model["shocks"]])
        for n, coeff in model["coeff"].items():
            finish, conditional = expit(np.einsum("ij,ikj->ki", x, coeff))
            safe = finish * conditional
            low = float(np.quantile(finish, 0.2))
            reserve = float(np.quantile(safe, 0.2))
            yield dict(
                day=day,
                name=n,
                km=km,
                p_finish=finish.mean(),
                p_reserve=safe.mean(),
                lower_finish=low,
                lower_reserve=reserve,
                qualifies=int(low >= 0.50 and reserve >= 0.35),
                expected=km * finish.mean(),
            )


def select(choices):
    eligible = choices[choices.qualifies == 1]
    if eligible.empty:
        return choices.loc[choices.km == 40].iloc[0]
    return eligible.sort_values(["expected", "km"], ascending=[False, True]).iloc[0]


def plan(model):
    scenarios = []
    selected = []
    for row in calendar("test"):
        if not row["launch"]:
            continue
        opts = pd.DataFrame(options(row["day"], model))
        scenarios.append(opts)
        for n in NAMES:
            selected.append(select(opts[opts.name == n]).to_dict())
    return pd.concat(scenarios, ignore_index=True), pd.DataFrame(selected)


def main():
    model = fit(pd.concat([read("ref_fit"), read("new_fit")]))
    model["sources"] = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in [
            Path(__file__),
            DOC / "ref_fit.csv",
            DOC / "new_fit.csv",
            OLD / "model.json",
            OLD / "cloud.npz",
            OLD / "solar.npz",
            OLD / "terrain.npz",
            OLD / "forecast.npz",
        ]
    }
    choices, selected = plan(model)
    files = {
        "planner.json": json.dumps(model, indent=1) + "\n",
        "options.csv": choices.to_csv(index=False, lineterminator="\n"),
        "declarations.csv": selected.to_csv(index=False, lineterminator="\n"),
    }
    for file, data in files.items():
        f = DOC / file
        if f.exists() and f.read_text() != data:
            raise ValueError(f"Changed planner {file}")
        f.write_text(data)
    print(pd.crosstab(selected.name, selected.km))
    print(selected.groupby("name").qualifies.sum())


if __name__ == "__main__":
    main()
