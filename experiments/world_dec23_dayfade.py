"""Availability of climb along a fixed route. No simulator or flight data imports."""

import numpy as np

STEPS = 21
FRACTION = np.linspace(0.0, 1.0, STEPS)
WEIGHT = np.r_[0.5, np.ones(STEPS - 2), 0.5] / (STEPS - 1)
PROFILES = ("moving", "static", "origin", "shifted")
SCORES = (*PROFILES, "clock")


def need(cond, message):
    if not cond:
        raise ValueError(message)


def schedule(path, start, limit):
    route = np.asarray(path, dtype=float)
    need(
        route.ndim == 2
        and route.shape[1] == 2
        and len(route) >= 2
        and np.isfinite(route).all()
        and (route[0] == 0).all(),
        "Invalid geometry",
    )
    need(
        np.isfinite([start, limit]).all() and 0 <= start <= 32400 and 0 < limit <= 21600,
        "Invalid time",
    )
    offsets = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    need((np.diff(offsets) > 0).all() and np.isfinite(offsets[-1]), "Invalid distance")
    x, y = [np.interp(FRACTION * offsets[-1], offsets, k) for k in route.T]
    duration = min(limit, offsets[-1] * 3.6 / 75.0)
    return x, y, start + FRACTION * duration


def deficit(net):
    return np.maximum(0.0, 0.5 - net) / 0.5


def summarize(net, uncertain, mask, clipped, times):
    need(
        all(v.shape == (STEPS,) for v in (net, uncertain, mask, clipped, times)),
        "Incomplete profile",
    )
    good = mask & np.isfinite(net) & np.isfinite(uncertain) & (uncertain >= 0)
    last = float(times[good][-1]) if good.any() else None
    row = dict(
        mask=good.tolist(),
        clipped=(good & clipped).tolist(),
        last_s=last,
        risk=None,
        low=None,
        high=None,
        below=None,
        first=None,
        final=None,
    )
    if good.all():
        delta = deficit(net)
        row.update(
            risk=float(WEIGHT @ delta),
            low=float(WEIGHT @ deficit(net + uncertain)),
            high=float(WEIGHT @ deficit(net - uncertain)),
            below=float(WEIGHT @ (net < 0.5)),
            first=float(np.mean(delta[:7])),
            final=float(np.mean(delta[-7:])),
        )
    return row


def predict(snapshot, points, start, limit):
    need(snapshot.asof_s == start and 0 <= start <= 32400, "Clock mismatch")
    x, y, t = schedule(points, start, limit)
    output = dict(
        start_s=start,
        eta_s=float(t[-1]),
        times=t.tolist(),
        clock=float(t[-1]),
        issue_s=None,
        received_s=None,
        delay_usable=False,
        lost_usable=False,
        profiles={},
    )
    if not snapshot.available:
        return output
    need(
        snapshot.issued_s == -10800
        and snapshot.published_s == snapshot.received_s == -60
        and snapshot.received_s <= start
        and snapshot.turn_sink_mps == 1.0,
        "Unexpected packet",
    )
    output.update(issue_s=-10800, received_s=-60, delay_usable=bool(start >= 7140))
    # One batch keeps the four controls on identical interpolation rules.
    pos_x = np.stack((x, x, np.zeros_like(x), x + 12000.0))
    pos_y = np.stack((y, y, np.zeros_like(y), y))
    when = np.stack((t, np.full_like(t, start), t, t))
    request = snapshot.sample(pos_x, pos_y, when, names=("net_mps", "uncertainty_mps"))
    for j, key in enumerate(PROFILES):
        mask = (
            np.asarray(request["valid"][j], bool)
            & (when[j] >= start)
            & (when[j] <= 32400)
            & (np.abs(pos_x[j]) <= 72000)
            & (np.abs(pos_y[j]) <= 72000)
        )
        output["profiles"][key] = summarize(
            request["net_mps"][j],
            request["uncertainty_mps"][j],
            mask,
            request["clipped"][j],
            when[j],
        )
    return output


def order(score):
    need(score.ndim == 1 and score.size and np.isfinite(score).all(), "Missing scores")
    idx = np.argsort(score, kind="stable")
    return idx, np.r_[0, np.flatnonzero(np.diff(score[idx])) + 1]


def auc(ranking, fail, total):
    idx, start = ranking
    yes = np.add.reduceat(fail[:, idx], start, axis=1)
    no = np.add.reduceat((total - fail)[:, idx], start, axis=1)
    denom = yes.sum(1) * no.sum(1)
    need((yes >= 0).all() and (no >= 0).all() and (denom > 0).all(), "Empty class")
    return ((np.cumsum(no, axis=1) - 0.5 * no) * yes).sum(1) / denom


def interval(sample):
    need(np.isfinite(sample).all(), "Bad replicate")
    return dict(value=float(sample[0]), ci975=np.quantile(sample[1:], [0.0125, 0.9875]).tolist())


def inference(fail, scores, groups, n=4000):
    """Two gusts, five parents, paired starts. Keep identical draws for all controls."""
    size = len(groups)
    need(
        size > 0
        and fail.shape == (2, 5, size)
        and np.isin(fail, [0, 1]).all()
        and set(scores) == set(SCORES)
        and all(v.shape == (size,) for v in scores.values()),
        "Wrong panel",
    )
    _, ids = np.unique(groups, return_inverse=True)
    nd = int(ids.max() + 1)
    rng = np.random.default_rng(73129)
    dw = np.vstack((np.ones(nd), rng.multinomial(nd, np.full(nd, 1 / nd), size=n)))
    pw = np.vstack((np.ones(5), rng.multinomial(5, np.full(5, 0.2), size=n)))
    ranking = {k: order(v) for k, v in scores.items()}
    result = {k: np.empty((2, n + 1)) for k in SCORES}
    for i in range(0, n + 1, 64):
        take = slice(i, i + 64)
        weights = dw[take][:, ids]
        for g in range(2):
            cases = (pw[take] @ fail[g]) * weights
            for k in SCORES:
                result[k][g, take] = auc(ranking[k], cases, 5 * weights)
    means = {k: r.mean(0) for k, r in result.items()}
    changes = {k: interval(means["moving"] - means[k]) for k in SCORES[1:]}
    gust = {k: r[:, 0].tolist() for k, r in result.items()}
    wins = all(
        v["ci975"][0] > 0 and (result["moving"][:, 0] > result[k][:, 0]).all()
        for k, v in changes.items()
    )
    return dict(
        overall={k: interval(v) for k, v in means.items()},
        by_gust=gust,
        contrasts=changes,
        win=wins,
    )
