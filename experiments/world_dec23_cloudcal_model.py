"""Calibrate each CloudCast chart once, using only its predecessor's new verification."""

import numpy as np
import world_dec23_cloudcast_model as cast
from world_dec23_cloudcast_model import need

MODES = ("standard", "missed")
NAMES = ("calibrated", "raw", "global", "displaced")
_EDGES = (0.2, 0.4, 0.6, 0.8)


def _bins(q):
    """Left-closed bins. Probability one belongs to the final bin."""
    return np.searchsorted(_EDGES, q, side="right")


def _correct(previous, current, observed):
    """Previous raw forecast errors, never residuals from a corrected chart."""
    good = np.isfinite(observed)
    q = previous[good]
    residual = observed[good] - q
    ids = _bins(q)
    totals = np.bincount(ids, weights=residual, minlength=5)
    counts = np.bincount(ids, minlength=5)
    bias = totals / (counts + 20)
    pooled = residual.sum() / (len(residual) + 20)
    return np.clip(current + bias[_bins(current)], 0, 1), np.clip(current + pooled, 0, 1)


def _latest(prefix, now, missed):
    """Match CloudCast receipt and expiry, preserving unknown pixels on the newest image."""
    t, r = prefix["stamps"], prefix["receipt"]
    usable = (t <= r) & (r <= now) & (now - t <= 2700)
    if missed:
        usable[-1] = False
    ids = np.flatnonzero(usable)
    if not len(ids):
        return -1, np.full(cast.X.shape, np.nan)
    j = int(ids[-1])
    return j, prefix["cloud"][j, cast.Y, cast.X]


def chart(day, a, reference):
    """Return forecasts and receipt diagnostics. No target frame enters any decision."""
    # This frozen helper calls predict with a prefix ending at i for each decision.
    # Use its replayed forecasts, not values supplied by the reference.
    replay = cast.chart(day, a)
    need(set(replay) == set(reference))
    for key, array in replay.items():
        check = reference[key]
        need(
            isinstance(check, np.ndarray)
            and check.shape == array.shape
            and check.dtype == array.dtype
            and check.tobytes() == array.tobytes()
        )
    cloud = a["cloud"]
    need(np.isin(cloud[np.isfinite(cloud)], (0, 1)).all())
    ts = cast.timing(day)
    out = {}
    for mode in MODES:
        original = replay[mode]
        support = replay[mode + "_support"]
        need(
            original.shape == (14, 6, 31, 31)
            and support.shape == (14, 4)
            and ((0 <= original) & (original <= 1)).all()
        )
        raw = original[:, cast.NAMES.index("combined")]
        shifted = original[:, cast.NAMES.index("displaced")]
        charts = np.empty((14, 4, 31, 31), dtype=np.float64)
        latest = np.full((14, 31, 31), -1, dtype=np.int8)
        valid = np.zeros(14, dtype=np.int64)
        updates = np.zeros(14, dtype=bool)
        for k in range(14):
            i = k + 1
            now = ts[i] + 360
            prefix = {key: value[: i + 1] for key, value in a.items()}
            j, observed = _latest(prefix, now, mode == "missed")
            need(support[k, 0] == (-1 if j < 0 else now - prefix["stamps"][j]))
            good = np.isfinite(observed)
            latest[k][good] = observed[good]
            # Only scan i verifies the raw prediction frozen at decision i-1.
            # No backfilling of missed or delayed updates with an older error.
            if j == i:
                valid[k] = good.sum()
            updates[k] = i >= 2 and 2 * valid[k] >= observed.size
            calibrated = pooled = raw[k]
            displaced = shifted[k]
            if updates[k]:
                calibrated, pooled = _correct(raw[k - 1], raw[k], observed)
                displaced, _ = _correct(shifted[k - 1], shifted[k], observed)
            charts[k] = calibrated, raw[k], pooled, displaced
        out[mode] = charts
        out[mode + "_support"] = support
        out[mode + "_last"] = latest
        out[mode + "_valid"] = valid
        out[mode + "_update"] = updates
    return out
