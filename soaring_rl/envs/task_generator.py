"""Random cross-country tasks: shape, size, thermal density, wind and time limit.

A ``TaskDistribution`` is a callable ``rng -> dict`` that ``SoaringEnv(task_sampler=...)`` calls on every
reset. Ranges with equal ends give a fixed value, so the same class describes both the training
distribution and the fixed buckets of the held-out test suite.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .task import TriangleTask, Waypoint

SHAPES = {1: 'out-and-return', 2: 'triangle', 3: 'quadrilateral'}


@dataclass(frozen=True)
class TaskDistribution:
    n_turnpoints: Sequence[int] = (1, 2, 3)
    total_km: Tuple[float, float] = (30.0, 200.0)
    thermal_density: Tuple[float, float] = (0.25, 0.7)
    wind_speed: Tuple[float, float] = (0.0, 5.0)
    min_leg_frac: float = 0.15          # shortest leg as a fraction of the task distance (2+ turnpoints)
    required_speed_kmh: float = 25.0    # time limit = distance / this speed, clipped below
    time_limit_s: Tuple[float, float] = (7200.0, 36000.0)
    # Optional, so older buckets draw exactly the same tasks:
    thermal_radius: Optional[Tuple[float, float]] = None     # median thermal radius (m), None = 450
    encounter_per_km: Optional[Tuple[float, float]] = None   # if set, density = encounters / (2 x radius)
    lift_sensor: Optional[str] = None                         # 'exact', 'vario' or 'off'
    wind_sensor: Optional[str] = None                         # 'exact' or 'estimate'
    thermal_drift: Optional[bool] = None                      # thermals and clouds move with the wind

    def __call__(self, rng: np.random.Generator) -> Dict:
        n = int(rng.choice(np.asarray(self.n_turnpoints)))
        total = float(rng.uniform(*self.total_km)) * 1000.0
        pts = _polygon(rng, n, self.min_leg_frac)
        per = _perimeter([(0.0, 0.0)] + pts + [(0.0, 0.0)])
        pts = [(x * total / per, y * total / per) for x, y in pts]
        max_time = float(np.clip(total / 1000.0 / self.required_speed_kmh * 3600.0, *self.time_limit_s))
        out = dict(turnpoints=pts, thermal_density=float(rng.uniform(*self.thermal_density)),
                   wind_speed=float(rng.uniform(*self.wind_speed)), max_time=max_time, shape=SHAPES.get(n, f'{n}-tp'))
        if self.thermal_radius is not None:
            out['thermal_radius'] = float(rng.uniform(*self.thermal_radius))
        if self.encounter_per_km is not None:
            # thermals met per km of straight flight ~ density x diameter (Allen 2006: N = 1.2 L / zi)
            out['encounter_per_km'] = float(rng.uniform(*self.encounter_per_km))
            out['thermal_density'] = out['encounter_per_km'] / (2.0 * out.get('thermal_radius', 450.0) / 1000.0)
        if self.lift_sensor is not None:
            out['lift_sensor'] = self.lift_sensor
        if self.wind_sensor is not None:
            out['wind_sensor'] = self.wind_sensor
        if self.thermal_drift is not None:
            out['thermal_drift'] = self.thermal_drift
        return out


def _perimeter(p):
    return sum(math.hypot(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]) for i in range(len(p) - 1))


def _polygon(rng, n, min_leg_frac, tries=200):
    """Turnpoints of a closed course that starts and ends at the origin, unit scale, random orientation."""
    base = rng.uniform(0, 2 * math.pi)
    if n == 1:
        return [(math.sin(base), math.cos(base))]
    for _ in range(tries):
        # turnpoints at increasing angles within a sector, so the course goes round without crossing itself
        span = rng.uniform(math.radians(60), math.radians(150) if n == 2 else math.radians(240))
        ang = base + np.sort(rng.uniform(0, span, n)); ang[0], ang[-1] = base, base + span
        r = rng.uniform(0.5, 1.0, n)
        pts = [(float(ri * math.sin(a)), float(ri * math.cos(a))) for ri, a in zip(r, ang)]
        ring = [(0.0, 0.0)] + pts + [(0.0, 0.0)]
        legs = [math.hypot(ring[i + 1][0] - ring[i][0], ring[i + 1][1] - ring[i][1]) for i in range(len(ring) - 1)]
        if min(legs) >= min_leg_frac * sum(legs):
            return pts
    return pts


def build_task(turnpoints) -> TriangleTask:
    """Course Start -> turnpoints -> Finish (at the start), with the standard cylinders."""
    wps = [Waypoint(x=0.0, y=0.0, radius=TriangleTask.START_RADIUS, name='Start', is_start=True)]
    wps += [Waypoint(x=x, y=y, radius=TriangleTask.TURN_RADIUS, name=f'TP{i + 1}') for i, (x, y) in enumerate(turnpoints)]
    wps.append(Waypoint(x=0.0, y=0.0, radius=TriangleTask.FINISH_RADIUS, name='Finish', is_finish=True))
    ring = [(w.x, w.y) for w in wps]
    task = TriangleTask(waypoints=wps, total_distance=_perimeter(ring), current_waypoint_idx=0)
    task._precompute_distances()
    return task


# Training distribution and the held-out test suite. Test tasks use seeds never used in training
# (training uses env seeds from the PPO seed; validation 20000+, test 30000+), and the 'stress'
# buckets go outside the training ranges.
TRAIN = TaskDistribution()
TEST_BUCKETS = {
    'in_dist': TRAIN,
    'short_30_60km': TaskDistribution(total_km=(30.0, 60.0)),
    'long_150_200km': TaskDistribution(total_km=(150.0, 200.0)),
    'weak_day_0.25_0.35': TaskDistribution(thermal_density=(0.25, 0.35)),
    'windy_4_5': TaskDistribution(wind_speed=(4.0, 5.0)),
    'stress_long_250_300km': TaskDistribution(total_km=(250.0, 300.0), time_limit_s=(7200.0, 43200.0)),
    'stress_weak_0.15_0.2': TaskDistribution(thermal_density=(0.15, 0.2)),
    'stress_wind_7_8': TaskDistribution(wind_speed=(7.0, 8.0)),
    'stress_5_turnpoints': TaskDistribution(n_turnpoints=(5,), min_leg_frac=0.08),
}

# Realistic sky (phase 3). Allen (2006, NASA/TM-2006-214382) gives updraft diameter
# 0.203 (z/zi)^(1/3) (1 - 0.25 z/zi) zi, about 280-350 m mid-boundary-layer for zi 2-2.5 km, and
# 1.2 / (zi x diameter) updrafts per km2, about 1.5-2.5. So: median radius 150 m, 1.5-2.5 per km2,
# a vario instead of the exact lift reading, a rough wind estimate instead of the exact wind, and
# thermals that drift with the wind. The WeGlide-fitted default (radius 450 m, 0.25-0.7 per
# km2) has a similar thermal count per km flown, but covers about 3x more ground with lift.
REAL_RADIUS = (150.0, 150.0)
BOSS = TaskDistribution(total_km=(50.0, 150.0), thermal_density=(1.5, 2.5), wind_speed=(0.0, 3.0),
                        thermal_radius=REAL_RADIUS, lift_sensor='vario', wind_sensor='estimate', thermal_drift=True)
# Curriculum: thermal width from today's wide thermals down to realistic, encounter rate from busy
# to sparse, always with the vario, the rough wind estimate and drifting thermals.
CURRICULUM = TaskDistribution(total_km=(30.0, 150.0), wind_speed=(0.0, 4.0), thermal_radius=(150.0, 450.0),
                              encounter_per_km=(0.1, 0.7), lift_sensor='vario', wind_sensor='estimate', thermal_drift=True)
# Same curriculum with the wind weighted up (10 m speed 1 to 4 m/s), for fine-tuning in wind.
CURRICULUM_WIND = TaskDistribution(total_km=(30.0, 150.0), wind_speed=(1.0, 4.0), thermal_radius=(150.0, 450.0),
                                   encounter_per_km=(0.1, 0.7), lift_sensor='vario', wind_sensor='estimate', thermal_drift=True)
# Harder curriculum (overnight work): the same mix stretched to stronger wind, sparser and narrower
# thermals, so training sees the conditions the condition sweep found hardest.
CURRICULUM_HARD = TaskDistribution(total_km=(30.0, 150.0), wind_speed=(0.0, 6.0), thermal_radius=(100.0, 450.0),
                                   encounter_per_km=(0.05, 0.7), lift_sensor='vario', wind_sensor='estimate', thermal_drift=True)
# Sparse and narrow (overnight work): realistic-to-narrow thermals met rarely, for searching and centring.
CURRICULUM_SPARSE = TaskDistribution(total_km=(30.0, 150.0), wind_speed=(0.0, 4.0), thermal_radius=(100.0, 250.0),
                                     encounter_per_km=(0.03, 0.3), lift_sensor='vario', wind_sensor='estimate', thermal_drift=True)
# Density sweep at realistic width: density per km2 -> thermals met per km of straight flight.
DENSITY_SWEEP = {f'dens_{d:g}': TaskDistribution(total_km=(50.0, 150.0), thermal_density=(d, d), wind_speed=(0.0, 3.0),
                                                  thermal_radius=REAL_RADIUS, lift_sensor='vario', wind_sensor='estimate', thermal_drift=True)
                 for d in (2.0, 1.0, 0.5, 0.25, 0.12)}
# One condition at a time away from the boss sky (density 2 per km2 where it is fixed). Wind is the
# 10 m reference speed; the log profile roughly doubles it at 1000 m (wind_4 is about 8 m/s aloft).
import dataclasses as _dc  # noqa: E402

_B2 = _dc.replace(BOSS, thermal_density=(2.0, 2.0))
CONDITION_SWEEP = {
    **{f'width_{r:g}m': _dc.replace(_B2, thermal_radius=(r, r)) for r in (100.0, 250.0, 450.0)},
    **{f'wind_{w:g}': _dc.replace(_B2, wind_speed=(w, w)) for w in (0.0, 2.0, 4.0, 6.0)},
    **{f'km_{k:g}': _dc.replace(_B2, total_km=(k * 0.9, k * 1.1), time_limit_s=(7200.0, 43200.0)) for k in (50, 100, 200, 300)},
}
REAL_BUCKETS = {'boss': BOSS, **DENSITY_SWEEP, **CONDITION_SWEEP}

# The held-out benchmark is split in two (docs/task_review.md). CORE_BUCKETS are conditions a pilot would
# fly a 50 to 200 km task in: a realistic thermal size and spacing for a good to average day, wind up to
# about 8 m/s aloft, and a time limit inside a soaring day. Report the core total as the headline number.
# STRESS_BUCKETS pair a task with a day it does not fit, or combine settings that do not occur together:
# 50 to 150 km at 25 km/h on a weak or blue day (dens_0.25, dens_0.12), 100 m thermals at 2 per km^2
# (narrow thermals come from shallow layers, where they are about 4x as dense), 12 m/s aloft with thermals
# drifting as intact columns (wind_6), and 300 km needing about 12 h of lift (km_300). They measure the open
# problems; report them separately. Bucket names and seeds are unchanged.
CORE_BUCKETS = ['boss', 'dens_2', 'dens_1', 'dens_0.5', 'width_250m', 'width_450m',
                'wind_0', 'wind_2', 'wind_4', 'km_50', 'km_100', 'km_200']
STRESS_BUCKETS = ['dens_0.25', 'dens_0.12', 'width_100m', 'wind_6', 'km_300']
