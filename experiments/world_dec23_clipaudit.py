"""Diagnostic quality flags and paired checks. Only fixed development forecasts."""

import numpy as np
import world_dec23_dayfade as d
import world_dec23_skyfields as sky
from world_dec23_dayfade import need

KINDS = ("moving", "static")
CAUSES = ("negative_heat", "high_heat", "deep_layer", "dewpoint")
FLAGS = (
    *CAUSES,
    "adjacent_heat",
    "adjacent_depth",
    "direct",
    "adjacent_only",
    "clipped",
    "uncertain",
    "long_lead",
    "stale",
    "unavailable",
    "edge",
    "delayed",
    "lost",
)


def quality(fc, x, y, t):
    x, y, t = np.broadcast_arrays(x, y, t)
    need(
        np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(t).all(),
        "Unknown position or time",
    )
    delivered = fc.received_s is not None
    need(
        (not delivered and not fc.available and fc.issued_s is None)
        or (
            delivered
            and fc.issued_s == -10800
            and fc.published_s == fc.received_s == -60
            and fc.received_s <= fc.asof_s
            and fc.age_s == fc.asof_s + 10800
            and fc.receipt_age_s == fc.asof_s + 60
        ),
        "Inconsistent receipt",
    )
    a = fc.sample(x, y, t, names=("net_mps", "uncertainty_mps"))
    inside, edge, weights = sky._weights(x, y, t, fc.asof_s, fc.available)
    net, u = a["net_mps"], a["uncertainty_mps"]
    ok = inside & a["valid"] & np.isfinite(u) & (u >= 0)
    heat = fc.clipped["heat_wm2"]
    depth = fc.clipped["depth_agl_m"]
    dew = fc.clipped["lcl_agl_m"]
    q = {name: np.zeros(t.shape, bool) for name in FLAGS}
    for index, w in weights:
        use = (w > 0) & ok
        k, j, i = index
        h = fc.layers["heat_wm2"][index]
        q["negative_heat"] |= use & heat[index] & (h == 0)
        q["high_heat"] |= use & heat[index] & (h == 700)
        q["deep_layer"] |= use & depth[index]
        q["dewpoint"] |= use & dew[index]
        for side in (-1, 1):
            hour = k + side
            mask = use & (hour >= 0) & (hour < len(fc.valid_s))
            prev = (np.clip(hour, 0, len(fc.valid_s) - 1), j, i)
            q["adjacent_heat"] |= mask & heat[prev]
            q["adjacent_depth"] |= mask & depth[prev]
    q["direct"] = np.logical_or.reduce([q[k] for k in CAUSES])
    q["adjacent_only"] = (~q["direct"]) & (q["adjacent_heat"] | q["adjacent_depth"])
    q["clipped"] = q["direct"] | q["adjacent_only"]
    need(np.array_equal(q["clipped"], ok & a["clipped"]), "Unattributed clipping")
    q["uncertain"] = ok & (net - u < 0.5) & (net + u >= 0.5)
    q["long_lead"] = ok & (t > 21600)
    q["stale"] = delivered & ((t > 32400) | (fc.asof_s > 32400))
    q["unavailable"] = ~ok
    q["edge"] = edge
    q["delayed"] = ok & (fc.asof_s >= 7140)
    return q, net, u


def record(fc, points, start, limit, ref):
    need(
        fc.available and fc.turn_sink_mps == 1 and fc.asof_s == ref["start_s"] == start,
        "Issue mismatch",
    )
    x, y, t = d.schedule(points, start, limit)
    need(
        np.array_equal(t, ref["times"])
        and start >= 0
        and ref["issue_s"] == fc.issued_s
        and ref["received_s"] == fc.received_s,
        "Moving clock",
    )
    when = np.stack([t, np.full_like(t, start)])
    q, net, u = quality(fc, x, y, when)
    for j, kind in enumerate(KINDS):
        old = ref["profiles"][kind]
        need(
            d.summarize(net[j], u[j], ~q["unavailable"][j], q["clipped"][j], when[j]) == old
            and old["risk"] is not None,
            "Missing or changed forecast",
        )
    return np.stack([q[k] for k in FLAGS], axis=-1)


def freeze(rows):
    flags = np.stack(rows)
    need(
        flags.ndim == 4 and flags.shape[1:] == (2, 21, len(FLAGS)) and flags.dtype == bool,
        "Wrong flags",
    )

    def counts(a):
        return dict(zip(FLAGS, a.sum(0).astype(int).tolist(), strict=True))

    clipped = flags[:, :, :, FLAGS.index("clipped")]
    clean = ~(clipped | flags[:, :, :, FLAGS.index("unavailable")]).any((1, 2))
    return dict(
        clean=clean.tolist(),
        profiles={
            kind: dict(
                anywhere=counts(flags[:, j].any(1)),
                columns=[counts(flags[:, j, i]) for i in range(21)],
            )
            for j, kind in enumerate(KINDS)
        },
    )


def compare(fail, risk, static, groups, draws=4000):
    n = len(groups)
    need(
        fail.shape == (2, 5, n)
        and np.isin(fail, [0, 1]).all()
        and n > 0
        and risk.shape == static.shape == (n,),
        "Mismatch",
    )
    _, ids = np.unique(groups, return_inverse=True)
    m = int(ids.max() + 1)
    need(m >= 2, "No geographic support")
    rng = np.random.default_rng(73129)
    dw = np.vstack((np.ones(m), rng.multinomial(m, np.full(m, 1 / m), size=draws)))
    pw = np.vstack((np.ones(5), rng.multinomial(5, np.full(5, 0.2), size=draws)))
    estimates = np.empty((2, 2, draws + 1))
    ranks = (d.order(risk), d.order(static))
    for i in range(0, draws + 1, 64):
        batch = slice(i, i + 64)
        w = dw[batch][:, ids]
        for g in range(2):
            cases = (pw[batch] @ fail[g]) * w
            for k in (0, 1):
                estimates[k, g, batch] = d.auc(ranks[k], cases, 5 * w)
    delta = (estimates[0] - estimates[1]).mean(0)
    gust = estimates[0, :, 0] - estimates[1, :, 0]
    contrast = d.interval(delta)
    return dict(
        starts=n,
        region_days=m,
        changing=float(estimates[0, :, 0].mean()),
        static=float(estimates[1, :, 0].mean()),
        contrast=contrast,
        ci95=np.quantile(delta[1:], [0.025, 0.975]).tolist(),
        gust_delta=gust.tolist(),
        positive=bool(contrast["ci975"][0] > 0 and (gust > 0).all()),
    )


def sensitivity(fail, moving, static, groups, clean, draws=4000):
    need(
        clean.dtype == bool
        and clean.shape == moving.shape == static.shape
        and clean.any()
        and not clean.all(),
        "Bad subset",
    )
    both = np.ones_like(clean)
    return {
        name: compare(fail[:, :, use], value[use], static[use], groups[use], draws)
        for name, value, use in [
            ("original", moving, both),
            ("clean", moving, clean),
            ("flagged", moving, ~clean),
            ("fallback", np.where(clean, moving, static), both),
        ]
    }
