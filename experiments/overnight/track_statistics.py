"""Compare GPS-derived circling and cruise behaviour with the same five-second estimator."""

import math

import numpy as np


def igc_points(payload):
    """Read valid IGC B fixes. Ignore names and use no file paths from the archive."""
    records = []
    for line in payload.decode("ascii", "ignore").splitlines():
        if len(line) < 35 or line[0] != "B" or line[24] != "A":
            continue
        try:
            hour, minute, sec = int(line[1:3]), int(line[3:5]), int(line[5:7])
            if int(line[9:14]) >= 60000 or int(line[18:23]) >= 60000:
                continue
            lat = int(line[7:9]) + int(line[9:14]) / 60000
            lon = int(line[15:18]) + int(line[18:23]) / 60000
            if (
                hour >= 24
                or minute >= 60
                or sec >= 60
                or lat > 90
                or lon > 180
                or line[14] not in "NS"
                or line[23] not in "EW"
            ):
                continue
            if line[14] == "S":
                lat = -lat
            if line[23] == "W":
                lon = -lon
            records.append(
                (3600 * hour + 60 * minute + sec, lat, lon, int(line[25:30]), int(line[30:35]))
            )
        except ValueError:
            continue
    if len(records) < 2:
        return np.empty((0, 4)), "none"
    arr = np.asarray(records, dtype=float)
    t, lat, lon, pressure, gps = arr.T
    t = t + 86400 * np.cumsum(np.r_[0, np.diff(t) < -43200])
    if np.any(np.diff(t) < 0):
        return np.empty((0, 4)), "invalid clock"
    distinct = np.r_[True, np.diff(t) > 0]
    t, lat, lon, pressure, gps = (a[distinct] for a in (t, lat, lon, pressure, gps))
    # Local horizontal increments account for longitude convergence at each latitude.
    lat, lon = np.radians(lat), np.unwrap(np.radians(lon))
    x = np.r_[0, np.cumsum(6371000 * np.cos(0.5 * (lat[1:] + lat[:-1])) * np.diff(lon))]
    y = 6371000 * (lat - lat[0])
    has_pressure = np.ptp(pressure) >= 20
    return np.column_stack((t, x, y, pressure if has_pressure else gps)), (
        "pressure" if has_pressure else "GNSS"
    )


def runs(labels):
    start = 0
    for end in np.flatnonzero(np.r_[np.diff(labels) != 0, True]) + 1:
        yield start, int(end)
        start = int(end)


def track_metrics(points, turn_threshold=3.0):
    """Ground track only; omit tow/arrival margins and disconnected telemetry."""
    if len(points) < 3:
        return None, "insufficient fixes"
    t, x, y, z = points.T
    dt = np.diff(t)
    if np.any(dt <= 0):
        return None, "nonmonotonic clock"
    vel = np.hypot(np.diff(x), np.diff(y)) / dt
    good = (dt <= 15) & (vel <= 90) & (np.abs(np.diff(z) / dt) <= 20)
    moving = good & (vel >= 12)
    # Require sustained movement at takeoff and arrival. A noisy isolated fix cannot set the window.
    air = [(a, b) for a, b in runs(moving.astype(int)) if moving[a] and t[b] - t[a] >= 15]
    if not air:
        return None, "no sustained movement"
    first, last = t[air[0][0]], t[air[-1][1]]
    if last - first < 3600:
        return None, "shorter than one hour"
    use = (t >= first) & (t <= last)
    if math.hypot(np.ptp(x[use]), np.ptp(y[use])) < 15000:
        return None, "span below 15 km"
    begin, end = first + 600, last - 300
    native_edges = good & (t[:-1] >= begin) & (t[1:] <= end)
    native_seconds = dt[native_edges].sum()
    gross_s = turn_s = revolutions = climbing_s = gain = straight_s = 0.0
    straight_speeds = []
    for lo, hi in runs(good.astype(int)):
        if not good[lo]:
            continue
        left = max(begin, t[lo])
        right = min(end, t[hi])
        grid = np.arange(5 * math.ceil(left / 5), right + 0.001, 5.0)
        if len(grid) < 4:
            continue
        a, b, h = [np.interp(grid, t[lo : hi + 1], v[lo : hi + 1]) for v in (x, y, z)]
        dx, dy = np.diff(a), np.diff(b)
        speed = np.hypot(dx, dy) / 5
        heading = np.arctan2(dx, dy)
        angle = np.degrees((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi)
        vz = (h[2:] - h[:-2]) / 10
        mid_speed = (speed[1:] + speed[:-1]) / 2
        valid = (speed[1:] >= 8) & (speed[:-1] >= 8)
        gross_s += 5 * int(valid.sum())
        direction = np.where(valid & (np.abs(angle) >= 5 * turn_threshold), np.sign(angle), 0)
        for i, j in runs(direction):
            if direction[i] == 0:
                continue
            rotation = abs(float(angle[i:j].sum()))
            if rotation < 270:
                continue
            seconds = 5 * (j - i)
            turn_s += seconds
            revolutions += rotation / 360
            climb = float(vz[i:j].mean())
            if climb >= 0.2:
                climbing_s += seconds
                gain += climb * seconds
        straight = valid & (np.abs(angle) <= 10)
        for i, j in runs(straight.astype(int)):
            if straight[i] and j - i >= 4:
                straight_s += 5 * (j - i)
                straight_speeds.extend(mid_speed[i:j])
    if not gross_s or gross_s < 0.90 * (end - begin):
        return None, "coverage below 90%"
    return dict(
        airborne_min=(last - first) / 60,
        fraction_native_seconds_at_one_hz=float(dt[native_edges & (dt == 1)].sum() / native_seconds)
        if native_seconds
        else 0.0,
        analysed_min=gross_s / 60,
        circling_pct=100 * turn_s / gross_s,
        rising_circle_pct=100 * climbing_s / gross_s,
        revolution_s=turn_s / revolutions if revolutions else None,
        rising_circle_mps=gain / climbing_s if climbing_s else None,
        straight_pct=100 * straight_s / gross_s,
        straight_ground_kmh=float(np.median(straight_speeds) * 3.6) if straight_speeds else None,
    ), "accepted"
