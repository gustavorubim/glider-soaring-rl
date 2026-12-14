"""Opt-in atmospheric ensembles for simulator experiments. Coordinates are local east/north."""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .clouds import make_cues
from .glider_dynamics import GliderDynamics
from .observed_wind import catalogue
from .soaring_env import SoaringEnv
from .street_field import StreetField
from .wind_model import WindModel

# Keep the independent Florida flight-development dates outside the profile fit.
HELD_FLIGHT_DAYS = frozenset({"2026-03-17", "2026-03-18", "2026-03-20"})


@dataclass(frozen=True)
class Background:
    """One launch-time background. Wind vectors point toward east and north, in m/s."""

    surface: tuple[float, float] | None = None
    at_750: tuple[float, float] | None = None
    at_1000: tuple[float, float] | None = None
    depth_m: float = 2100.0
    heat_w_m2: float = 180.0
    cloud_fraction: float = 0.5
    convergence_mps: float = 0.0
    strength_scale: float = 1.0

    def __post_init__(self):
        for vector in (self.surface, self.at_750, self.at_1000):
            if vector is not None and (len(vector) != 2 or not np.isfinite(vector).all()):
                raise ValueError("Expected finite east and north wind components")
        if not (
            300 <= self.depth_m <= 4000
            and -300 <= self.heat_w_m2 <= 1500
            and 0 <= self.cloud_fraction <= 1
            and 0 <= self.convergence_mps <= 3
            and 0.25 <= self.strength_scale <= 4
        ):
            raise ValueError("Background outside the supported simulator range")

    def observations(self):
        return {
            z: wind
            for z, wind in [(0, self.surface), (750, self.at_750), (1000, self.at_1000)]
            if wind is not None
        }


@dataclass(frozen=True)
class Response:
    """Explicit sensitivity parameters, independent of hidden air motion."""

    drag_factor: float = 1.0
    bank_rate_deg_s: float = 30.0
    mass_kg: float | None = None
    lag_s: float | None = None
    baro_drift_sd_m: float = 2.0

    def __post_init__(self):
        if not (
            0.7 <= self.drag_factor <= 1.5
            and 1 <= self.bank_rate_deg_s <= 45
            and 0 <= self.baro_drift_sd_m <= 50
        ):
            raise ValueError("Invalid response sensitivity")
        if self.mass_kg is not None and not 350 <= self.mass_kg <= 700:
            raise ValueError("Invalid simulated mass")
        if self.lag_s is not None and not 0.1 <= self.lag_s <= 20:
            raise ValueError("Invalid vario time constant")


@dataclass(frozen=True)
class ProfileFit:
    """Conditional mean plus complete training-day residuals to preserve correlated shear."""

    heights: np.ndarray
    anchors: tuple[int, ...]
    coefficients: np.ndarray
    errors: np.ndarray

    def mean(self, observed):
        if tuple(sorted(observed)) != self.anchors:
            raise ValueError("Wrong profile anchors")
        row = np.array([1.0, *(v for z in self.anchors for v in observed[z])])
        return (row @ self.coefficients).reshape(-1, 2)

    def sample(self, observed, rng):
        return self.mean(observed) + self.errors[rng.integers(len(self.errors))]


@lru_cache(maxsize=8)
def wind_fit(anchors=(1000,)):
    """Fit only the repository's pre-declared Tampa training split."""
    heights, days = catalogue()
    if tuple(sorted(set(anchors))) != anchors or not set(anchors).issubset({0, 750, 1000}):
        raise ValueError("Available anchors are surface, 750 and 1000 m AGL")
    data = np.stack([profile for date, profile in days["train"] if date not in HELD_FLIGHT_DAYS])
    ix = np.isin(heights, anchors)
    features = np.column_stack([np.ones(len(data)), data[:, ix].reshape(len(data), -1)])
    coeff = np.linalg.lstsq(features, data.reshape(len(data), -1), rcond=None)[0]
    errors = data - (features @ coeff).reshape(data.shape)
    errors[:, ix] = 0.0
    coeff.flags.writeable = errors.flags.writeable = False
    return ProfileFit(heights, anchors, coeff, errors)


class AdvectedWind(WindModel):
    """Finite random Fourier gust field shared by all trajectories on a launch."""

    def __init__(self, heights, profile, seed):
        east, north = profile[heights == 1000][0]
        super().__init__(
            mean_speed=math.hypot(east, north), mean_direction=math.atan2(-east, -north), seed=seed
        )
        self.measured_wind = heights, profile[:, 0], profile[:, 1]
        self.time = 0.0
        angle = self.rng.uniform(0.0, math.tau, 18)
        k = math.tau / np.geomspace(200.0, 5500.0, len(angle))
        self.kx = k * np.sin(angle)
        self.ky = k * np.cos(angle)
        self.kz = k * self.rng.normal(0, 1.5, len(angle))
        self.phase = self.rng.uniform(0.0, math.tau, len(angle))
        self.frequency = self.kx * east + self.ky * north + self.rng.normal(0.0, 0.015, len(angle))
        self.weights = self.rng.normal(size=(3, len(k))) * math.sqrt(2 / len(k))

    def get_wind(self, x, y, altitude, airspeed=25.0, dt=1.0, include_turbulence=True):
        east, north = self.get_wind_at_altitude(altitude)
        if not include_turbulence:
            return east, north, 0.0
        angles = (
            self.phase + self.kx * x + self.ky * y + self.kz * altitude - self.frequency * self.time
        )
        u, v, w = self.weights @ np.cos(angles)
        amp = (0.25 + 0.05 * self.mean_speed) * math.exp(-max(altitude - 100, 0) / 1400)
        # Match WindModel's telemetry contract. The energy auditor reads the
        # exact vertical perturbation applied by the most recent physics step.
        self._turb_x, self._turb_y, self._turb_z = u * amp, v * amp, w * amp * 0.55
        return east + self._turb_x, north + self._turb_y, self._turb_z


class ColumnField(StreetField):
    """Cloud-marked and unmarked cycling plumes in a periodic, sheared atmosphere."""

    def configure(self, background, wind, rng):
        self.background = background
        self._thermal_top_alt[:] = background.depth_m * rng.uniform(0.83, 1.09, len(self.thermals))
        self._thermal_base_alt[:] = np.minimum(self._thermal_base_alt, 0.9 * self._thermal_top_alt)
        self.organize(wind.mean_direction, rng)
        # StreetField computes compensating subsidence by integrating every core.
        # Extend its interpolation grid when the selected boundary layer is deep.
        if background.depth_m * 1.09 > self.heights[-1]:
            old = self.heights
            self.heights = np.arange(0.0, 4501.0, 75.0)
            tops = self._thermal_top_alt
            # Any nonzero height above the near-surface taper and below 40% of
            # the lowest top supplies the height-independent radial contribution.
            radial = self.integrals[4] / (0.6 + old[4] / tops)
            extra = np.maximum(0.0, 1 - self.heights[len(old) :, None] / tops) / 0.6
            self.integrals = np.vstack([self.integrals, extra * radial])
        self.plume_scale = (max(background.heat_w_m2, 0.0) * background.depth_m / (180 * 2100)) ** (
            1 / 3
        )
        self.amplitude *= self.plume_scale
        count = len(self.thermals)
        self.peak = self._thermal_strength * 1.65 * self.plume_scale * background.strength_scale
        self.period_s = rng.uniform(590, 1520, count)
        self.duty = rng.uniform(0.64, 0.94, count)
        self.initial_phase = rng.uniform(0, 1, count)
        self.front_x = rng.uniform(self.bounds[0], self.bounds[2])
        # Cue visibility must not change the underlying weather or sensor noise.
        rng = np.random.default_rng(int(rng.integers(0, 2**31)))
        # Generate unrelated cloud decoys separately from the delayed plume cues.
        self.cues = make_cues(self, rng, p_detect=0.0, false_frac=0.32 * background.cloud_fraction)
        mask = rng.random(count) < 0.90 * background.cloud_fraction
        self.indices = np.flatnonzero(mask)
        n = len(self.indices)
        fixed = self.cues
        false = ~fixed.real
        fixed.x = np.r_[self._thermal_x[mask] + rng.normal(0.0, 290, n), fixed.x[false]]
        fixed.y = np.r_[self._thermal_y[mask] + rng.normal(0.0, 290, n), fixed.y[false]]
        fixed.s = np.r_[self.peak[mask] * rng.lognormal(0.0, 0.6, n), fixed.s[false]]
        fixed.real = np.r_[np.ones(n, bool), np.zeros(false.sum(), bool)]
        self.cloud_strength = fixed.s[:n].copy()
        # Tilt relative to the advecting layer. Cap slope to avoid treating
        # strong unobserved shear as precise knowledge of core location.
        self.z = np.arange(0.0, 4501.0, 50.0)
        reference = wind.get_wind_at_altitude(1000.0)
        profile = np.array([wind.get_wind_at_altitude(h) for h in self.z])
        slopes = (profile - reference) / max(2.0, 3 * self.plume_scale)
        slopes /= np.maximum(1.0, np.linalg.norm(slopes, axis=1, keepdims=True) / 0.65)
        self.offsets = np.vstack([np.zeros(2), np.cumsum(25 * (slopes[1:] + slopes[:-1]), axis=0)])
        self.offsets -= self.offsets[20]
        tx, ty = self.tilt(background.depth_m)
        fixed.x[:n] += tx
        fixed.y[:n] += ty
        self.update(0.0)

    def tilt(self, alt):
        return tuple(np.interp(alt, self.z, d) for d in self.offsets.T)

    def pulse(self, t):
        a = ((self.initial_phase + t / self.period_s) % 1) / self.duty
        return np.minimum(1, np.maximum(0, np.minimum(a, 1 - a) * 5))

    def update(self, t):
        self.time = t
        self._thermal_strength[:] = self.peak * self.pulse(t)
        self._thermal_active[:] = self._thermal_strength > 0.0
        self.cues.s[: len(self.indices)] = self.cloud_strength * self.pulse(t - 70)[self.indices]
        self.refresh_sink()
        self._cached_statistics = None

    def get_statistics(self):
        if self._cached_statistics is not None:
            return self._cached_statistics
        active = self._thermal_active
        if not np.any(active):
            return {"n_thermals": 0}
        self._cached_statistics = dict(
            n_thermals=int(active.sum()),
            radius_mean=float(self._thermal_radius[active].mean()),
            radius_std=float(self._thermal_radius[active].std()),
            strength_mean=float(self._thermal_strength[active].mean()),
            strength_std=float(self._thermal_strength[active].std()),
        )
        return self._cached_statistics

    def get_lift(self, x, y, alt):
        if not 0 < alt < self.background.depth_m * 1.09:
            return 0.0
        tx, ty = self.tilt(alt)
        lift = super().get_lift(x - tx, y - ty, alt)
        a = self.background.convergence_mps
        if a:
            width = self.period[0]
            dx = ((x - self.front_x - 1.5 * self.time + width / 2) % width) - width / 2
            # A moving convergence band with a broader compensating return.
            narrow = math.exp(-0.5 * (dx / 850) ** 2)
            broad = math.exp(-0.5 * (dx / 3400) ** 2)
            ratio = (
                0.25
                * math.erf(width / (1700 * math.sqrt(2)))
                / math.erf(width / (6800 * math.sqrt(2)))
            )
            lift += (
                a
                * (narrow - ratio * broad)
                * math.sin(math.pi * min(1.0, alt / self.background.depth_m))
            )
        return lift


class RealisticSoaringEnv(SoaringEnv):
    """Pass directly into PilotPanel to retain the autonomous observation contract."""

    def __init__(self, background=Background(), response=Response(), **kwargs):
        super().__init__(
            sky_profile="shifted",
            thermal_drift=True,
            lift_sensor="vario",
            wind_sensor="estimate",
            **kwargs,
        )
        self.background = background
        self.response = response
        self._baro_drift = 0.0

    def reset(self, *, seed=None, options=None):
        self._baro_drift = 0.0
        super().reset(seed=seed, options=options)
        if not (
            self.thermal_drift and self.lift_sensor == "vario" and self.wind_sensor == "estimate"
        ):
            raise ValueError("Task sampler must preserve drifting thermals and cockpit sensors")
        self._drift_height = 1000.0
        rng = np.random.default_rng([int(self._np_random.integers(0, 2**31)), 886])
        obs = self.background.observations()
        fit = wind_fit(tuple(sorted(obs)))
        profile = fit.sample(obs, rng)
        self.wind = AdvectedWind(fit.heights, profile, int(rng.integers(0, 2**31)))
        s = self.state
        u, v = self.wind.get_wind_at_altitude(s.alt)
        s.vx += u - s.wind_x
        s.vy += v - s.wind_y
        s.wind_x, s.wind_y = u, v
        self.thermals = ColumnField(
            self.thermals.bounds,
            self.thermal_density,
            seed=int(rng.integers(0, 2**31)),
            radius_mean=self.thermal_radius,
        )
        self.thermals.configure(self.background, self.wind, rng)
        self.cues = self.thermals.cues
        self._baro_rng = np.random.default_rng(int(rng.integers(0, 2**31)))
        p = self.response
        if p.lag_s is not None:
            self._climb_lag = p.lag_s
        if p.mass_kg is not None:
            self.glider.MASS = p.mass_kg
        self.glider.CD0 = GliderDynamics.CD0 * p.drag_factor
        self.glider.MAX_BANK_RATE = math.radians(p.bank_rate_deg_s)
        self._prev_potential = self._potential(self.task.distance_to_go(s.x, s.y))
        self.task_meta.update(
            wind_speed_1000m=self.wind.mean_speed, depth_m=self.background.depth_m
        )
        return self._get_observation(), self._get_info()

    @property
    def pilot_altitude(self):
        return super().pilot_altitude + self._baro_drift

    def _get_observation(self):
        obs = super()._get_observation()
        obs[12] = self.sensed_lift
        return obs

    def _age_thermals(self, time):
        if isinstance(self.thermals, ColumnField):
            self.thermals.update(time)
        else:
            super()._age_thermals(time)

    def step(self, action):
        self.wind.time = self.time
        a = math.exp(-self.dt / 120)
        self._baro_drift = (
            a * self._baro_drift
            + math.sqrt(1 - a * a)
            * self.response.baro_drift_sd_m
            * self._baro_rng.standard_normal()
        )
        return super().step(action)
