"""Regional forecast grids, fixed route geometry and separate simulator verification weather."""

import json
import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
from horizon_archive import DOC, LONGITUDE, SCALE
from scipy.ndimage import map_coordinates
from season import Sky, context, plan

from soaring_rl.envs.task_generator import TaskDistribution, build_task

DISTANCES = (40, 60, 80, 100)


@lru_cache(2)
def grids(name):
    log = json.loads((DOC / "inventory.json").read_text())
    accepted = [r for r in log if r["status"] == "ok"]
    with np.load(DOC / f"{name}.npz") as data:
        days = data["days"].tolist()
        values = data["grid"] / SCALE
    if days != [r["day"] for r in accepted] or len(days) != len(set(days)):
        raise ValueError("Calendar mismatch")
    for r in accepted:
        issue = r["13"]["issue"]
        if r["13"]["receipt"] > issue + 14400 or r["16"]["issue"] != issue + 10800:
            raise ValueError("Invalid weather timestamp")
    if values.shape != (len(days), 7, 21, 21, 5) or not np.isfinite(values).all():
        raise ValueError("Malformed weather")
    return dict(zip(days, values, strict=True))


def center(grid):
    return {17 + i: tuple(row) for i, row in enumerate(grid[:, 10, 10])}


@lru_cache(1)
def offers():
    return {
        row["day"]: (
            row["split"],
            plan(row["day"], row["split"], center(grids("forecast")[row["day"]])),
        )
        for row in json.loads((DOC / "inventory.json").read_text())
        if row["status"] == "ok"
    }


def available(split):
    return [(d, p) for d, (s, p) in offers().items() if split == s and p]


def route(p):
    # Geometry is public before the declaration. Its seed is independent of physics.
    r = np.random.default_rng([int(p.day), 405])
    dist = TaskDistribution(n_turnpoints=(p.points,), total_km=(120, 120))
    pts = np.asarray(dist(r)["turnpoints"]) * p.km / 120
    return np.vstack(([0.0, 0.0], pts, [0.0, 0.0]))


def power(grid):
    return np.cbrt(np.maximum(grid[..., 2], 0) * np.maximum(grid[..., 4], 0) / (1500 * 300))


def coords(x, y):
    # Local ENU to the archive grid with the Lambert rotation at the center.
    angle = math.radians(LONGITUDE + 97.5) * math.sin(math.radians(38.5))
    c, s = math.cos(angle), math.sin(angle)
    return 10 + (x * s + y * c) / 6000, 10 + (x * c - y * s) / 6000


def sample(field, t, x, y):
    return map_coordinates(field, [t - 17, *coords(x, y)], order=1, mode="nearest")


def corridor(p):
    ring = route(p)
    legs = np.diff(ring, axis=0)
    lengths = np.linalg.norm(legs, axis=1)
    km = np.r_[0, np.cumsum(lengths)] / 1000
    progress = np.linspace(0, p.km, 41)
    x, y = [np.interp(progress, km, axis) for axis in ring.T]
    along = (legs / lengths[:, None])[np.searchsorted(km[1:-1], progress)]
    return p.hour + progress / 38, x, y, along


def forecast_context(p):
    return context(p, center(grids("forecast")[p.day]))


class Regional(Sky):
    """Use the hidden later cycle for the simulator. Advection carries the pattern with the plumes."""

    def __init__(self, p, seed, change):
        self.declared = p
        self.grid = grids("verification")[p.day]
        # Sampling the longest route keeps the bounds, RNG draws and cloud field invariant to resizing.
        full = replace(p, km=120)
        super().__init__(full, center(self.grid), seed, change)
        previous = self.task_sampler
        self.task_sampler = lambda rng: dict(previous(rng), turnpoints=route(full)[1:-1].tolist())

    def reset(self, **kw):
        self.pattern = None
        super().reset(**kw)
        p = self.declared
        self.task = build_task(route(p)[1:-1].tolist())
        self.task_meta["total_km"] = p.km
        self._cached_nav_info = None
        s = self.state
        self._prev_dist_to_wp = self.task.get_nav_info(s.x, s.y)["dist_to_wp"]
        self._prev_remaining_distance = self.task.remaining_distance
        self._prev_potential = self._potential(self.task.distance_to_go(s.x, s.y))
        f = self.thermals
        field = power(self.grid)
        xy = coords(f._thermal_x, f._thermal_y)
        base = max(0.25, field[p.hour - 17, 10, 10])
        self.pattern = (
            np.asarray([map_coordinates(layer, xy, order=1, mode="nearest") for layer in field])
            / base
        )
        self._age_thermals(0)
        return self._get_observation(), self._get_info()

    def _age_thermals(self, time):
        # The base simulator initializes a temporary field before installing ColumnField.
        if self.pattern is None:
            return super()._age_thermals(time)
        pos = min(6, self.declared.hour - 17 + time / 3600)
        i = min(int(pos), 5)
        factor = self.pattern[i] * (1 - (pos - i)) + self.pattern[i + 1] * (pos - i)
        if self.change == "decay":
            factor *= max(0.2, min(1.0, 1 - (time - 600) / 1800))
        f = self.thermals
        f.peak[:] = self.initial_peak * factor
        f.cloud_strength[:] = self.initial_cloud * factor[f.indices]
        f.update(time)
