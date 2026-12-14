"""Independent wind EKF and a risk-sensitive, single-leg speed advisory. SI units."""

import math

import numpy as np
from cockpit import NAMES, InstrumentsV1, polar
from pilot_inputs import project

ADVANCED = NAMES + (
    "ekf_valid",
    "wind_e_sd",
    "wind_n_sd",
    "wind_corr",
    "tas_scale_bias",
    "innovation_z",
    "robust_valid",
    "robust_speed",
    "risk_zero_lift",
    "robust_loss_sd",
    "robust_speed_delta",
    "time_spread",
)


class WindEKF:
    """Random-walk east/north wind and TAS calibration ratio. Never reads simulation truth."""

    def __init__(self):
        self.e = self.n = 0.0
        self.scale = 1.0
        self.p = np.diag([16.0, 16.0, 0.03**2])
        self.z = 0.0
        self.fixes = 0
        self.last = None

    def predict(self):
        self.p[0, 0] += 0.025
        self.p[1, 1] += 0.025
        self.p[2, 2] += 1e-8

    def update(self, t, gps_e, gps_n, tas, prior=None):
        if self.last is not None and t <= self.last:
            return
        if prior is not None and self.last is None:
            self.e, self.n = prior
            self.p[0, 0] = self.p[1, 1] = 2.25
        u, v = gps_e - self.e, gps_n - self.n
        mag = math.hypot(u, v)
        if mag < 1 or not 5 <= tas <= 80:
            return
        h = np.array([-self.scale * u / mag, -self.scale * v / mag, mag])
        ph = self.p @ h
        variance = float(h @ ph) + 0.35**2 + 0.17**2
        residual = tas - self.scale * mag
        self.z = residual / math.sqrt(variance)
        if abs(self.z) > 5:
            return
        self.e, self.n, self.scale = np.array([self.e, self.n, self.scale]) + ph * (
            residual / variance
        )
        self.scale = min(1.15, max(0.85, self.scale))
        self.p -= np.outer(ph, ph) / variance
        self.last = t
        self.fixes += 1

    def ready(self, t):
        return (
            self.last is not None
            and t - self.last <= 2
            and self.fixes >= 8
            and max(self.p[0, 0], self.p[1, 1]) < 9
        )

    def components(self, angle):
        s, c = math.sin(angle), math.cos(angle)
        mat = np.array([[s, c], [c, -s]])
        covariance = mat @ self.p[:2, :2] @ mat.T
        return project(self.e, self.n, angle), covariance


# Symmetric quadrature. Unit variance per dimension. All scenarios share one action.
SIGNS = np.array([[i, j, k] for i in (-1.0, 1.0) for j in (-1.0, 1.0) for k in (-1.0, 1.0)])
SPEEDS = np.arange(20.0, 35.0)[:, None]


def plan(coeff, wind, cov, climb, spread, distance, altitude, tas):
    """Minimize mean time + tail time + costs of reserve shortfall. Replan on new fixes."""
    if distance <= 1:
        return None
    # Forecast error floors account for wind changes and imperfect polar/airmass prediction.
    w = np.asarray(wind) + SIGNS[:, :2] @ np.linalg.cholesky(cov + np.eye(2) * 1.5**2).T
    rate = np.maximum(0.2, climb + SIGNS[:, 2] * max(0.25, spread))
    v = SPEEDS
    a, b, c = coeff
    ground = np.sqrt(np.maximum(0, v * v - w[:, 1] ** 2)) + w[:, 0]
    feasible = ((ground > 1) & (v > abs(w[:, 1]))).all(axis=1)
    if not feasible.any():
        return None
    seconds = distance / np.maximum(1, ground)
    loss = seconds * ((a * v + b) * v + c)
    shortfall = np.maximum(loss - (altitude - 300 + (tas * tas - 24**2) / 19.62), 0)
    time = seconds + shortfall / rate
    mean = time.mean(axis=1)
    # Equal-weight worst quarter over eight scenarios.
    tail = np.sort(time, axis=1)[:, -2:].mean(axis=1)
    cost = 0.65 * mean + 0.35 * tail + shortfall.mean(axis=1) / 2
    i = int(np.argmin(np.where(feasible, cost, np.inf)))
    return (
        float(v[i, 0]),
        float((shortfall[i] > 0).mean()),
        float(loss[i].std()),
        float(time[i].std()),
    )


class Advanced(InstrumentsV1):
    def __init__(self, solver):
        self.solver = solver
        super().__init__("visual")
        self.names = ADVANCED

    def reset(self):
        super().reset()
        self.filter = WindEKF()
        self.advice = None
        self.trigger = None

    def estimate(self, t, a, valid, fresh):
        residual, history = super().estimate(t, a, valid, fresh)
        k = self.filter
        k.predict()
        if {"gps", "air"} <= fresh and all(self.bus.latest[s].sample == t for s in ("gps", "air")):
            k.update(t, a.gps_e, a.gps_n, a.tas, valid.get("wind"))
        if k.ready(t):
            self.wind = complex(k.e, k.n)
        self.valid = valid
        return residual, history

    def observe(self, fix):
        original = super().observe(fix)
        t, n = fix.tick, fix.nav
        extra = np.zeros(len(ADVANCED) - len(NAMES), np.float32)
        k = self.filter
        ready = k.ready(t)
        if ready:
            se, sn = math.sqrt(k.p[0, 0]), math.sqrt(k.p[1, 1])
            extra[:6] = [1, se, sn, k.p[0, 1] / (se * sn), 10 * (k.scale - 1), k.z / 3]
        self.display["robust"] = None
        if self.solver and ready and self.display["stf"] is not None:
            mc, _, clean, water = self.valid["setting"]
            trigger = (mc, clean, water, len(n.legs))
            if self.trigger != trigger or t % 5 == 0:
                self.trigger = trigger
                height, tas, *_ = self.valid["air"]
                distance = n.distance if n.legs else n.distance - n.finish_radius
                estimate = 0.5 * (mc + self.display["mean"])
                self.advice = plan(
                    polar(clean, water),
                    *k.components(n.bearing),
                    estimate,
                    self.display["sd"],
                    distance,
                    height,
                    tas,
                )
            if self.advice:
                v, p, sd, variation = self.advice
                self.display["robust"] = v
                extra[6:] = [
                    1,
                    (v - 24) / 10,
                    p,
                    sd / 500,
                    (v - self.display["stf"]) / 10,
                    variation / 1000,
                ]
        else:
            self.trigger = self.advice = None
        if not np.isfinite(extra).all():
            raise ValueError("Non-finite uncertainty")
        return np.concatenate([original, extra.clip(-10, 10)])
