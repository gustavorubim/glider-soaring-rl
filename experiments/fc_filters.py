"""B. Score time-aligned instrument estimates on independent, recorded Route flights."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fc_instruments import Vario
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/flight-computer"


def wind_filter(obs, air, valid):
    # Complex linear Kalman model, y = wind + bias * measured air vector.
    # Multiplication by a complex bias models both scale and heading offset.
    wind = beta = 0j
    p, q, r = 9.0, 0j, 0.001
    out = []
    for z, u, keep in zip(obs, air, valid, strict=True):
        p += 0.008
        r += 1e-9
        if keep:
            a = p + q * u.conjugate()
            b = q.conjugate() + r * u.conjugate()
            den = (a + u * b).real + 0.27
            innov = z - wind - u * beta
            wind += a * innov / den
            beta += b * innov / den
            p -= abs(a) ** 2 / den
            q -= a * b.conjugate() / den
            r -= abs(b) ** 2 / den
        out.append((wind, p))
    x, var = np.array(out).T
    return x, np.sqrt(4.60517 * var.real)


def lag(x, up):
    if not up:
        x = -x
    return np.flatnonzero((x[:-1] < (1 if up else -0.4)) & (x[1:] >= (1 if up else -0.4))) + 1


def measured(pred, events, up):
    if not len(events):
        return np.nan
    hit = pred > 1 if up else pred < 0.4
    wait = np.searchsorted(np.r_[np.flatnonzero(hit), len(pred) + 20], events)
    return np.minimum(np.r_[np.flatnonzero(hit), len(pred) + 20][wait] - events, 15).mean()


def score(path):
    with np.load(path) as z:
        s = dict(zip(z["fields"], z["trace"].T, strict=True))
        seed = json.loads(str(z["row"]))["seed"]
    rng = np.random.default_rng(seed)
    # Position uses trapezoidal integration. Estimate the same time-averaged wind.
    pos = s["x"] + 1j * s["y"]
    air = s["speed"] * (np.sin(s["heading"]) + 1j * np.cos(s["heading"]))
    u = (air[1:-1] + air[:-2]) / 2
    truth = np.diff(pos)[:-1] - u
    n = len(u)

    def noise():
        return rng.standard_normal(n) + 1j * rng.standard_normal(n)

    gps = u + truth + 0.17 * noise()
    tas = u * (1 + 0.018 * rng.normal() + 0.022j * rng.normal()) + 0.42 * noise()
    fused = s["wx"][2:] + 1j * s["wy"][2:]
    airlift = s["air_lift"][1:-1]
    netto = s["netto"][2:]
    rows = []
    for faulty in (False, True):
        ok = np.ones(n, bool)
        if faulty:
            ok[(np.arange(n) % 90 >= 25) & (np.arange(n) % 90 < 30)] = False
        idx = np.maximum.accumulate(np.arange(n) * ok)
        k = Vario()
        est = np.array([k.update(x) for x in netto[idx]])
        wind, radius = wind_filter(gps - tas, tas, ok)

        def smooth(t):
            return lfilter([1 / (t + 1)], [1, -t / (t + 1)], netto[idx])

        for name, pred, actual, interval in [
            ("netto", netto[idx], airlift, None),
            ("short", smooth(5), airlift, None),
            ("long", smooth(35), airlift, None),
            ("kalman", est[:, 0], airlift, est[:, 2] * 1.645),
            ("import", fused[idx], truth, None),
            ("gps", (gps - tas)[idx], truth, None),
            ("windKF", wind, truth, radius),
        ]:
            error = np.abs(pred - actual)
            vertical = not np.iscomplexobj(pred)
            for phase, mask in dict(
                all=np.ones(n, bool),
                turn=abs(s["bank"][1:-1]) >= 20,
                straight=abs(s["bank"][1:-1]) < 10,
                gust=abs(np.diff(truth, prepend=truth[0])) > 0.35,
                outage=~ok,
            ).items():
                if not mask.any():
                    continue
                row = dict(
                    seed=seed,
                    fault=faulty,
                    phase=phase,
                    method=name,
                    n=mask.sum(),
                    rmse=np.mean(error[mask] ** 2) ** 0.5,
                    coverage=np.mean(error[mask] < interval[mask])
                    if interval is not None
                    else np.nan,
                )
                if vertical and phase == "all":
                    row.update(
                        entry=measured(pred, lag(actual, True), True),
                        fade=measured(pred, lag(actual, False), False),
                        false=np.mean((pred > 1) & (actual < 0.4)),
                    )
                    if name == "kalman":
                        row["innovation_rms"] = np.mean(est[:, 3] ** 2) ** 0.5
                rows.append(row)
    return rows


if __name__ == "__main__":
    paths = sorted((ROOT / "experiments/results/energy/extension").glob("*-completion-route.npz"))
    assert len(paths) == 204
    df = pd.DataFrame([r for p in paths for r in score(p)])
    table = df.groupby(["fault", "phase", "method"]).agg(
        {
            "n": "sum",
            **{k: "mean" for k in ["rmse", "coverage", "entry", "fade", "false", "innovation_rms"]},
        }
    )
    table.to_csv(REPORT / "filters.csv", float_format="%.6f")
    print(table.xs("all", level=1).round(3).to_string())
