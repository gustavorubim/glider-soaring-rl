"""One-frame-late cloud verification in CloudCal's missed-receipt replay."""

import numpy as np
import world_dec23_cloudcal_model as cal
from world_dec23_cloudcast_model import need, timing

MODES = cal.MODES
NAMES = cal.NAMES


def chart(day, a, reference):
    """Keep the standard replay intact and modify only missed-mode corrections."""
    out = cal.chart(day, a, reference)
    charts = out["missed"]
    updates = out["missed_update"]
    counts = out["missed_valid"]
    need(not updates.any() and not counts.any())
    ts = timing(day)
    raw = charts[:, NAMES.index("raw")]
    # Freeze the original eastward predictions before writing corrections.
    shifted = charts[:, NAMES.index("displaced")].copy()
    for k in range(14):
        # At decision k, scan k+1 is suppressed. The last allowed scan k
        # verifies decision k-2, whose target was nominally ts[k].
        now = ts[k + 1] + 360
        t, receipt = a["stamps"][k], a["receipt"][k]
        need(abs(t - ts[k]) <= 120 and t <= receipt)
        ready = receipt <= now and 0 <= now - t <= 2700
        need(out["missed_support"][k, 0] == (now - t if ready else -1))
        last = out["missed_last"][k]
        if not ready:
            need((last == -1).all())
            continue
        counts[k] = np.count_nonzero(last != -1)
        if k < 2 or 2 * counts[k] < last.size:
            continue
        observed = np.where(last == -1, np.nan, last)
        calibrated, pooled = cal._correct(raw[k - 2], raw[k], observed)
        displaced, _ = cal._correct(shifted[k - 2], shifted[k], observed)
        charts[k, NAMES.index("calibrated")] = calibrated
        charts[k, NAMES.index("global")] = pooled
        charts[k, NAMES.index("displaced")] = displaced
        updates[k] = True
    return out
