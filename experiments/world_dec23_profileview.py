"""Aggregate issued weather on a declared schedule. No outcome or flight data."""

import numpy as np
import world_dec23_dayfade as d
from world_dec23_dayfade import need

LEVELS = ("10", "925", "850")
NET = "net_mps"
UNC = "uncertainty_mps"
DEPTH = "depth_agl_m"
TOP = "ceiling_agl_m"
WINDS = tuple(f"{axis}{level}_mps" for level in LEVELS for axis in ("u", "v"))
NAMES = (NET, UNC, DEPTH, TOP, *WINDS)
COLUMNS = ("net", "scale", "depth", "ceiling", "age_h", "along10", "along925", "along850")
FLAGS = ("edge", "clipped", "valid")


def headings(points):
    # The forward leg owns the turnpoint. At the finish keep the final leg.
    vec = np.diff(np.asarray(points, dtype=float), axis=0)
    ds = np.linalg.norm(vec, axis=1)
    need(len(ds) and (ds > 0).all() and np.isfinite(ds).all(), "Invalid leg")
    ends = ds.cumsum()
    i = np.searchsorted(ends[:-1], d.FRACTION * ends[-1], side="right")
    return (vec / ds[:, None])[i].T


def profile(fc, points, start, limit, control=None):
    x, y, t = d.schedule(points, start, limit)
    need(
        fc.asof_s == start
        and fc.turn_sink_mps == 1
        and all(fc.units.get(k) == ("m AGL" if k in (DEPTH, TOP) else "m/s") for k in NAMES),
        "Wrong issue parameters",
    )
    if not fc.available:
        need(
            fc.received_s is None and fc.issued_s is None and control is None,
            "Unexpected delivery loss",
        )
        return dict(
            **{c: np.full(d.STEPS, np.nan) for c in COLUMNS},
            **{k: np.zeros(d.STEPS, bool) for k in FLAGS},
            delayed=False,
        )
    need(fc.issued_s == -10800 and fc.published_s == fc.received_s == -60, "Wrong packet")
    q = fc.sample(x, y, t, names=NAMES)
    need(
        set(q) == set(NAMES) | set(FLAGS) | {"wind_valid"}
        and all(a.shape == (d.STEPS,) for a in q.values()),
        "Unknown columns",
    )
    for key in NAMES:
        need(q[key].dtype.kind == "f" and not np.isinf(q[key]).any(), "Invalid values")
    need(all(q[key].dtype == np.dtype(bool) for key in FLAGS), "Bad mask")
    inside = (np.abs(x) <= 72000) & (np.abs(y) <= 72000) & (t <= 32400)
    need(all(not np.isfinite(q[k][~inside]).any() for k in NAMES), "Outside coverage")
    net, scale, depth, top = [q[k] for k in (NET, UNC, DEPTH, TOP)]
    need(
        np.array_equal(q["valid"], np.isfinite(net))
        and not (
            (net < -1.000001)
            | (scale < 0)
            | (depth < 0)
            | (depth > 4500.000001)
            | (top < 0)
            | (top > depth + 1e-5)
            | ((net < 0.5) & (top > 0))
        ).any()
        and all(not (np.abs(q[k]) > 150.000001).any() for k in WINDS),
        "Invalid layer",
    )
    valid = q["valid"] & np.isfinite(scale)
    if control is not None:
        need(
            np.array_equal(t, control["times"])
            and control["issue_s"] == fc.issued_s
            and control["received_s"] == fc.received_s
            and control["start_s"] == start
            and control["delay_usable"] == (start >= 7140)
            and control["lost_usable"] is False,
            "Clock mismatch",
        )
        original = control["profiles"]["moving"]
        rebuilt = d.summarize(net, scale, valid, np.asarray(original["clipped"], bool), t)
        # Compare all forecast statistics. The archived clipping mask covers two
        # fields only. Display clipping includes the extra wind and depth fields.
        need(
            rebuilt == original and np.all(~np.array(original["clipped"]) | q["clipped"]),
            "Changed preflight projection",
        )
    east, north = headings(points)
    along = {
        f"along{level}": east * q[f"u{level}_mps"] + north * q[f"v{level}_mps"] for level in LEVELS
    }
    return dict(
        net=net,
        scale=scale,
        depth=depth,
        ceiling=top,
        valid=valid,
        edge=q["edge"],
        clipped=q["clipped"],
        age_h=np.where(inside, (t - fc.issued_s) / 3600, np.nan),
        delayed=bool(start >= 7140),
        **along,
    )


def distribution(x):
    ok = x[np.isfinite(x)]
    return dict(
        count=len(ok), p10_p50_p90=np.quantile(ok, [0.1, 0.5, 0.9]).tolist() if ok.size else None
    )


def aggregate(rows):
    need(
        len(rows) > 0 and all(set(row) == set(COLUMNS) | set(FLAGS) | {"delayed"} for row in rows),
        "Unexpected field",
    )
    data = {key: np.stack([r[key] for r in rows]) for key in COLUMNS + FLAGS}
    delayed = np.array([r["delayed"] for r in rows])
    need(
        all(v.shape == (len(rows), d.STEPS) for v in data.values())
        and delayed.dtype == bool
        and all(data[k].dtype == bool for k in FLAGS)
        and np.array_equal(data["valid"], np.isfinite(data["net"]) & np.isfinite(data["scale"])),
        "Mask mismatch",
    )
    cols = []
    for i, f in enumerate(d.FRACTION):
        mask = data["valid"][:, i]
        n, s = data["net"][mask, i], data["scale"][mask, i]
        below = [int(np.sum(n + sign * s < 0.5)) for sign in (1, 0, -1)]
        cols.append(
            dict(
                fraction=float(f),
                supported=int(mask.sum()),
                below=below,
                delayed=int((mask & delayed).sum()),
                edge=int(data["edge"][:, i].sum()),
                clipped=int(data["clipped"][:, i].sum()),
                values={k: distribution(data[k][:, i]) for k in COLUMNS},
            )
        )
    return dict(starts=len(rows), delivered_late=int(delayed.sum()), lost_support=0, columns=cols)
