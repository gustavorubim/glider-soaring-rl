"""Fixed decisions on weather-only grids. No knowledge of flight paths."""

from datetime import datetime, timezone

import numpy as np
from scipy.ndimage import convolve, map_coordinates

NAMES = ("combined", "still", "wind", "motion", "blend", "displaced")
Y, X = np.mgrid[15:46, 15:46]


def need(ok):
    if not ok:
        raise ValueError("Invalid cloud chart inputs")


def timing(day):
    start = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()
    return start + 15 * 3600 + 240 + 1800 * np.arange(16)


def shift(old, new):
    goal = new[10:51, 10:51]
    best = None
    for y in range(-8, 9):
        for x in range(-8, 9):
            diff = goal - old[10 - y : 51 - y, 10 - x : 51 - x]
            good = np.isfinite(diff)
            if good.mean() < 0.8:
                continue
            row = (float(np.square(diff[good]).mean()), y * y + x * x, y, x)
            if best is None or row < best:
                best = row
    return None if best is None else best[2:]


def smooth(a):
    count = convolve(np.isfinite(a).astype(float), np.ones((3, 3)), mode="constant")
    values = convolve(np.nan_to_num(a), np.ones((3, 3)), mode="constant")
    return np.where(count >= 5, values / np.maximum(count, 1), np.nan)


def sample(field, y, x, base):
    value = map_coordinates(field, [y, x], order=1, mode="constant", cval=np.nan)
    return np.where(np.isfinite(value), value, base)


def predict(a, now, eta, missing):
    # a contains only slots scheduled before now, including delayed frames.
    t, r = a["stamps"], a["receipt"]
    keep = (r <= now) & (now - t <= 2700)
    if missing:
        keep[-1] = False
    ids = np.flatnonzero(keep)
    fill = np.full(X.shape, 0.5)
    if not len(ids):
        return np.stack([fill] * len(NAMES)), [-1, 0, 0, 0]
    i = ids[-1]
    need(t[i] <= r[i] <= now < eta)
    lead = eta - t[i]
    image = smooth(a["cloud"][i])
    xy = (Y, X)
    wind = a["wind_receipt"][i][xy]
    u = a["u"][i][xy]
    v = a["v"][i][xy]
    ready = (wind <= now) & np.isfinite(u) & np.isfinite(v) & np.isfinite(wind)
    east = np.where(ready, u, 0) * lead / 2000
    north = np.where(ready, v, 0) * lead / 2000
    move = None
    if len(ids) >= 2:
        j = ids[-2]
        dt = t[i] - t[j]
        if abs(dt - 1800) <= 120:
            move = shift(a["cloud"][j], a["cloud"][i])
    dy, dx = (0, 0) if move is None else np.asarray(move) * lead / dt

    def members(x):
        still = sample(image, Y, x, fill)
        wind = sample(image, Y - north, x - east, still)
        drift = sample(image, Y - dy, x - dx, still)
        return (wind + drift) / 2, still, wind, drift, (wind + still) / 2

    return np.stack([*members(X), members(X + 6)[0]]), [
        now - t[i],
        float(ready.mean()),
        float(move is not None),
        float(np.isfinite(image[xy]).mean()),
    ]


def chart(day, a):
    ts = timing(day)
    t, r = a["stamps"], a["receipt"]
    need(
        set(a) == {"stamps", "receipt", "wind_receipt", "u", "v", "cloud"}
        and t.shape == r.shape == (16,)
        and (abs(t - ts) <= 120).all()
        and (r >= t).all()
        and np.isfinite(r).all()
    )
    for k in ("wind_receipt", "u", "v", "cloud"):
        need(a[k].shape == (16, 61, 61) and not np.isinf(a[k]).any())
    output = {}
    for mode in ("standard", "missed"):
        p, info = [], []
        for i in range(1, 15):
            prefix = {k: v[: i + 1] for k, v in a.items()}
            values, meta = predict(prefix, ts[i] + 360, ts[i + 1], mode == "missed")
            p.append(values)
            info.append(meta)
        output[mode] = np.stack(p)
        output[mode + "_support"] = np.stack(info)
    return output


def assess(data, charts):
    days = sorted(data)
    need(len(days) == 10 and set(charts) == set(days))
    draw = np.random.default_rng(73108).integers(0, 10, (4000, 10))
    results = {}
    for mode in ("standard", "missed"):
        rows = []
        for day in days:
            truth = data[day]["cloud"][2:, 15:46, 15:46]
            good = np.isfinite(truth)
            y = truth[good]
            a = charts[day]
            p = a[mode].transpose(1, 0, 2, 3)[:, good]
            age, wind, motion, support = a[mode + "_support"].T
            need(
                p.shape == (6, len(y))
                and len(y) > 0
                and np.isin(y, [0, 1]).all()
                and np.isfinite(p).all()
                and (p >= 0).all()
                and (p <= 1).all()
            )
            rows.append(
                dict(
                    day=day,
                    valid=len(y),
                    truth=float(y.mean()),
                    forecast=float(p[0].mean()),
                    missing=int((age < 0).sum()),
                    wind=float(wind.mean()),
                    motion=int(motion.sum()),
                    coverage=float(support.mean()),
                    ages=age[age >= 0].tolist(),
                    brier=dict(zip(NAMES, np.square(p - y).mean(1).tolist(), strict=True)),
                )
            )
        scores = {k: np.array([row["brier"][k] for row in rows]) for k in NAMES}
        diffs = {}
        for k in NAMES[1:]:
            z = scores[k] - scores["combined"]
            loo = (z.sum() - z) / 9
            diffs[k] = dict(
                gain=float(z.mean()),
                wins=int((z > 0).sum()),
                ci975=np.percentile(z[draw].mean(1), [1.25, 98.75]).tolist(),
                omit=[float(loo.min()), float(loo.max())],
            )
        ages = [v for row in rows for v in row["ages"]]
        results[mode] = dict(
            days=rows,
            comparisons=diffs,
            brier={k: float(v.mean()) for k, v in scores.items()},
            valid=sum(r["valid"] for r in rows),
            motion=sum(r["motion"] for r in rows),
            missing=sum(r["missing"] for r in rows),
            median_age=float(np.median(ages)) if ages else None,
            **{
                k: float(np.mean([r[k] for r in rows]))
                for k in ("coverage", "wind", "truth", "forecast")
            },
        )
    d = results["standard"]["comparisons"]
    reasons = [k for k in ("still", "wind", "blend") if d[k]["ci975"][0] <= 0]
    if d["displaced"]["gain"] <= 0:
        reasons.append("displaced")
    return dict(
        **results,
        gate=dict(passed=not reasons, failures=reasons, promotion=False),
        weather_only=True,
        decisions=140,
        seed=73108,
        draws=4000,
    )
