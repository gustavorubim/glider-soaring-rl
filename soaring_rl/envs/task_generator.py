"""Random cross-country tasks: shape, size, thermal density, wind and time limit.

A ``TaskDistribution`` is a callable ``rng -> dict`` that ``SoaringEnv(task_sampler=...)`` calls on every
reset. Ranges with equal ends give a fixed value, so the same class describes both the training
distribution and the fixed buckets of the held-out test suite.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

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

    def __call__(self, rng: np.random.Generator) -> Dict:
        n = int(rng.choice(np.asarray(self.n_turnpoints)))
        total = float(rng.uniform(*self.total_km)) * 1000.0
        pts = _polygon(rng, n, self.min_leg_frac)
        per = _perimeter([(0.0, 0.0)] + pts + [(0.0, 0.0)])
        pts = [(x * total / per, y * total / per) for x, y in pts]
        max_time = float(np.clip(total / 1000.0 / self.required_speed_kmh * 3600.0, *self.time_limit_s))
        return dict(turnpoints=pts, thermal_density=float(rng.uniform(*self.thermal_density)),
                    wind_speed=float(rng.uniform(*self.wind_speed)), max_time=max_time, shape=SHAPES.get(n, f'{n}-tp'))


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
