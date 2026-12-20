"""Issued-only preflight timing sensitivities. No trajectory or weather-truth inputs."""

from dataclasses import dataclass

import numpy as np

NAMES = ("direct", "left", "right")
CASES = ("nominal", "conservative")
BASE_MPS = 80.0 / 3.6
END_S = 32400.0
RADIUS_M = 72000.0


@dataclass(frozen=True)
class Polar:
    """Declared World parameters in SI units. Mass includes the declared ballast."""

    area: float
    d_mass: float
    d_cd0: float
    d_k: float
    v_top: float

    def __post_init__(self):
        values = np.array([self.area, self.d_mass, self.d_cd0, self.d_k, self.v_top], float)
        if not np.isfinite(values).all() or np.any(values <= 0) or self.v_top < 14:
            raise ValueError("Invalid declared polar")


def registered(glider_name, ballast_kg=0.0):
    """Convenience for the World registry. No scenario generation or aircraft perturbations."""
    from soaring_rl.world import gliders

    if glider_name not in gliders.GLIDERS or not 0 <= ballast_kg <= gliders.GLIDERS[glider_name][6]:
        raise ValueError("Unknown aircraft or unsupported ballast")
    s, m, c, k, vne, _ = gliders.polar(gliders.NAMES.index(glider_name), ballast_kg)
    return Polar(s, m, 1.03 * c, k, 0.8 * vne)


def paths(waypoints_m):
    """(direct, left, right) x route nodes x east/north. Every vertex stays fixed."""
    w = np.asarray(waypoints_m, float)
    if w.ndim != 2 or w.shape[1] != 2 or len(w) < 2 or not np.isfinite(w).all():
        raise ValueError("Expected a finite course including departure and finish")
    delta = np.diff(w, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if (length <= 0).any() or (length > 2e6).any():
        raise ValueError("Expected nondegenerate local legs")
    offset = np.minimum(6000.0, 0.12 * length)
    normal = np.stack((-delta[:, 1], delta[:, 0]), axis=1) / length[:, None]
    side = np.array([0.0, 1.0, -1.0])[:, None]
    pieces = [np.broadcast_to(w[0], (3, 1, 2))]
    for i, d in enumerate(length):
        mid = 0.5 * (w[i] + w[i + 1]) + side * normal[i] * offset[i]
        n = int(np.ceil(np.hypot(0.5 * d, offset[i]) / 6000))
        for a, b in ((w[i], mid), (mid, w[i + 1])):
            pieces.append(np.linspace(a + 0 * mid, b + 0 * mid, n + 1, axis=1)[:, 1:])
    return np.concatenate(pieces, axis=1)


def _polar(p, h, mc):
    """Vectorized World gliders.density, coefficients, speed_to_fly and sink."""
    rho = 1.225 * np.exp(-h / 9200.0)
    a = rho * p.area * p.d_cd0 / (2 * p.d_mass * 9.81)
    b = 2 * p.d_k * p.d_mass * 9.81 / (rho * p.area)
    v = np.maximum((b / a) ** 0.25, (mc / (2 * a)) ** (1 / 3))
    for _ in range(5):
        v = np.maximum(v - (2 * a * v**3 - 2 * b / v - mc) / (6 * a * v**2 + 2 * b / v**2), 8.0)
    v = np.clip(v, 14.0, p.v_top)
    return v, a * v**3 + b / v


def _wind(tas, unit, u, v):
    along = u * unit[..., 0] + v * unit[..., 1]
    cross = v * unit[..., 0] - u * unit[..., 1]
    square = tas**2 - cross**2
    speed = along + np.sqrt(np.maximum(square, 0.0))
    return np.where((square >= 0) & (speed > 0), speed, np.nan)


def _allocate(loss, floor, mid_floor, cap, rate, start):
    """Carry unserviceable height requirements back to the last usable station."""
    spent = np.cumsum(loss, axis=1)
    before = np.column_stack((np.zeros(len(loss)), spent[:, :-1]))
    nodes = floor[:, :-1] + before
    required = np.maximum(nodes, mid_floor + before + 0.5 * loss)
    tail = floor[:, -1] + spent[:, -1]
    supply = np.where(rate > 0, cap + before, -np.inf)
    for i in reversed(range(loss.shape[1])):
        required[:, i] = np.maximum(required[:, i], tail)
        tail = np.where(supply[:, i] >= required[:, i], nodes[:, i], required[:, i])
    initial = floor[:, 0] if start is None else np.full(len(loss), start)
    gains = np.diff(np.maximum.accumulate(np.column_stack((initial, required)), axis=1), axis=1)
    feasible = (initial >= tail) & np.all((gains == 0) | (supply >= required), axis=1)
    climb = np.divide(gains, rate, out=np.zeros_like(gains), where=rate > 0)
    return gains, climb, feasible


def _samples(fields, pos, times, level, conservative):
    u, v = f"u{level}_mps", f"v{level}_mps"
    names = ("terrain_msl_m", "ceiling_agl_m", "net_mps", "uncertainty_mps", u, v)
    try:
        raw = fields.sample(pos[..., 0], pos[..., 1], times, names=names)
    except TypeError as exc:
        if "unexpected keyword argument 'names'" not in str(exc):
            raise
        raw = fields.sample(pos[..., 0], pos[..., 1], times)

    def fetch(key, default=np.nan):
        return np.broadcast_to(np.asarray(raw.get(key, default), float), times.shape)

    ok = fetch("valid") == 1
    terrain, ceiling, net, unc, east, north = map(fetch, names)
    ok &= np.isfinite(terrain) & np.isfinite(ceiling) & (ceiling >= 0) & np.isfinite(net)
    n = (times.shape[1] - 1) // 3
    mid = slice(-n, None)
    ok[:, mid] &= np.isfinite(east[:, mid]) & np.isfinite(north[:, mid])
    if level == "10":
        ok[:, mid] &= fetch("wind_valid", True)[:, mid] == 1
    ok &= (~conservative[:, None]) | (np.isfinite(unc) & (unc >= 0))
    adjusted = net - np.where(conservative[:, None], unc, 0.0)
    return ok.all(axis=1), (terrain, ceiling, adjusted, east[:, mid], north[:, mid])


def _budget(data, dist, unit, polar, reserve, start):
    terrain, ceiling, net, u, v = data
    n = dist.shape[1]
    a, b, m = slice(0, n), slice(n + 1, 2 * n + 1), slice(-n, None)
    band = np.minimum(ceiling[:, a], ceiling[:, b])
    cap = terrain[:, a] + band
    rate = np.minimum(net[:, a], net[:, b])
    rate = np.where((rate >= 0.5) & (band > reserve), rate, 0.0)
    height = terrain[:, m] + reserve + 0.5 * np.maximum(ceiling[:, m] - reserve, 0.0)
    tas, sink = _polar(polar, height, rate)
    speed = _wind(tas, unit, u, v)
    # Invalid lanes are discarded, never substituted with a usable speed.
    glide = np.divide(dist, speed, out=np.zeros_like(dist), where=np.isfinite(speed))
    loss = glide * sink
    gain, climb, feasible = _allocate(
        loss, terrain[:, : n + 1] + reserve, terrain[:, m] + reserve, cap, rate, start
    )
    return feasible & np.isfinite(speed).all(axis=1), glide, climb, loss, gain


def _empty(distance, reason):
    return dict(
        valid=False,
        late=None,
        feasible=False,
        reason=reason,
        eta_s=None,
        elapsed_s=None,
        xc_kmh=None,
        distance_km=float(distance) / 1000,
        glide_s=None,
        climb_s=None,
        loss_m=None,
        climb_m=None,
        thermal_probability=None,
        spacing_m=None,
    )


def _timed(distance, declared, start, deadline, elapsed):
    rec = _empty(distance, None)
    eta = float(start + elapsed)
    late = bool(eta > deadline)
    rec.update(
        valid=True,
        late=late,
        feasible=not late,
        reason="late" if late else None,
        eta_s=eta,
        elapsed_s=float(elapsed),
        xc_kmh=float(3.6 * declared / elapsed),
    )
    return rec


def _thermal(model, rec, mid, times, weights):
    """Only separately supplied, local predictions. No completion probability."""
    sample = model(mid[:, 0].copy(), mid[:, 1].copy(), times.copy())
    for key in ("thermal_probability", "spacing_m"):
        x = np.broadcast_to(np.asarray(sample.get(key, np.nan), float), times.shape)
        if np.isfinite(x).all() and (
            (0 <= x).all() and (x <= 1).all() if key == "thermal_probability" else (x > 0).all()
        ):
            rec[key] = float(np.average(x, weights=weights))


def estimate(
    fields,
    waypoints_m,
    *,
    start_s,
    deadline_s,
    polar,
    start_msl_m=None,
    reserve_m=300.0,
    wind_level="10",
    thermal_model=None,
):
    """Time three fixed paths under one delivered forecast. All clocks relative to 16 UTC.

    Every weather estimate is conditional on exploitable lift at the integration stations.
    A separately estimated thermal_model(x_m,y_m,valid_s) may add local diagnostics only.
    """
    level = str(wind_level)
    if level not in {"10", "925", "850"} or not isinstance(polar, Polar):
        raise ValueError("Use a declared polar and one supported wind level")
    if (
        not np.isfinite([start_s, deadline_s, reserve_m]).all()
        or reserve_m < 0
        or (start_msl_m is not None and not np.isfinite(start_msl_m))
    ):
        raise ValueError("Invalid preflight clock or altitude")
    nodes = np.tile(paths(waypoints_m), (2, 1, 1))
    delta = np.diff(nodes, axis=1)
    dist = np.linalg.norm(delta, axis=2)
    unit = delta / dist[:, :, None]
    mid = 0.5 * (nodes[:, :-1] + nodes[:, 1:])
    # One query per iteration for arrivals, departures after climbing, glide midpoints.
    pos = np.concatenate((nodes, nodes[:, :-1], mid), axis=1)
    lengths = dist.sum(axis=1)
    declared = float(lengths[0])
    inside = (np.abs(nodes) <= RADIUS_M).all(axis=(1, 2)) & (0 <= start_s <= END_S)
    baseline = _empty(declared, "missing")
    if inside[0] and start_s + declared / BASE_MPS <= END_S:
        baseline = _timed(declared, declared, start_s, deadline_s, declared / BASE_MPS)
    rows = [_empty(length, "missing") for length in lengths]
    received, age = fields.received_s, fields.age_s
    ready = (
        received is not None
        and age is not None
        and np.isfinite([age, received]).all()
        and 0 <= age <= start_s + 10800
        and received <= start_s
    )
    active = np.flatnonzero(inside & ready)
    # Compress only the initial numerical guess near end of day. Even a faster-than-80
    # route must stay in the issued horizon on every forecast-derived update.
    prior = np.column_stack((np.zeros(len(nodes)), np.cumsum(dist, axis=1))) / BASE_MPS
    scale = np.clip((END_S - start_s) / prior[:, -1], 0.0, 1.0)
    arrival = np.minimum(END_S, start_s + prior * scale[:, None])
    depart = arrival[:, :-1].copy()
    for sweep in range(8):
        active = active[arrival[active, -1] <= END_S]
        if not len(active):
            break
        times = np.concatenate(
            (arrival[active], depart[active], 0.5 * (depart[active] + arrival[active, 1:])), axis=1
        )
        ok, data = _samples(fields, pos[active], times, level, active >= len(NAMES))
        active = active[ok]
        if not len(active):
            break
        can, glide, climb, loss, gain = _budget(
            tuple(v[ok] for v in data), dist[active], unit[active], polar, reserve_m, start_msl_m
        )
        new = start_s + np.column_stack((np.zeros(len(active)), np.cumsum(glide + climb, axis=1)))
        dep = new[:, :-1] + climb
        err = np.maximum(
            np.abs(new - arrival[active]).max(axis=1), np.abs(dep - depart[active]).max(axis=1)
        )
        arrival[active], depart[active] = new, dep
        pending = []
        for j, k in enumerate(active):
            if not can[j]:
                rows[k] = _empty(lengths[k], "unreachable")
            elif not np.isfinite(new[j, -1]) or new[j, -1] > END_S:
                continue
            elif err[j] > 1:
                if sweep == 7:
                    rows[k] = _empty(lengths[k], "nonconverged")
                else:
                    pending.append(k)
            else:
                rec = _timed(lengths[k], declared, start_s, deadline_s, new[j, -1] - start_s)
                rec.update(
                    glide_s=float(glide[j].sum()),
                    climb_s=float(climb[j].sum()),
                    climb_m=float(gain[j].sum()),
                    loss_m=float(loss[j].sum()),
                )
                if thermal_model is not None:
                    _thermal(thermal_model, rec, mid[k], 0.5 * (dep[j] + new[j, 1:]), dist[k])
                rows[k] = rec
        active = np.asarray(pending, dtype=int)
    routes = {
        name: {case: rows[i + len(NAMES) * j] for j, case in enumerate(CASES)}
        for i, name in enumerate(NAMES)
    }
    best = {
        case: min(
            (name for name in NAMES if routes[name][case]["feasible"]),
            key=lambda name: routes[name][case]["elapsed_s"],
            default=None,
        )
        for case in CASES
    }
    sensitivity = {
        name: (
            pair["conservative"]["elapsed_s"] - pair["nominal"]["elapsed_s"]
            if all(r["valid"] for r in pair.values())
            else None
        )
        for name, pair in routes.items()
    }
    return dict(
        routes=routes,
        best=best,
        sensitivity_s=sensitivity,
        baseline=baseline,
        wind_level=level,
        declared_km=declared / 1000.0,
    )
