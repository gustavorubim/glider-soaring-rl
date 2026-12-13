"""Data-only, causal feature pipeline for the autonomous simulator policy.

Coordinates are metres east/north. Angles are radians clockwise from true north.
Wind is velocity toward east/north. No calculation receives the simulator.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from fc_instruments import Vario, mc


@dataclass(frozen=True, slots=True)
class Instruments:
    tick: int
    east: float
    north: float
    altitude: float
    tas: float
    heading: float
    bank: float
    yaw_rate: float
    gps_e: float
    gps_n: float
    gross: float
    netto: float
    wind_e: float
    wind_n: float
    sample_tick: int  # timestamp of gross, netto and wind, received by tick


@dataclass(frozen=True, slots=True)
class Navigation:
    bearing: float
    distance: float
    remaining: float
    total: float
    started: bool
    deadline: float
    floor: float
    # Centre-to-centre remaining legs, (metres, bearing). Credit finish cylinder only.
    legs: tuple[tuple[float, float], ...]
    finish_radius: float


@dataclass(frozen=True, slots=True)
class Frame:
    panel: Instruments
    nav: Navigation
    clouds: tuple[float, ...] = ()


def project(east, north, angle):
    sn, cs = math.sin(angle), math.cos(angle)
    return east * sn + north * cs, east * cs - north * sn


# The 63 original slots keep the same order and scaling as Completion.
BASE = (
    "bearing_sin",
    "bearing_cos",
    "wp_distance",
    "task_fraction",
    "height",
    "gross",
    "netto",
    "tas",
    "bank",
    "yaw_rate",
    "time_left",
    "started",
    "tailwind",
    "crosswind",
) + tuple(f"cloud_{i}" for i in range(49))


def base(frame):
    a, n = frame.panel, frame.nav
    rel = n.bearing - a.heading
    along, cross = project(a.wind_e, a.wind_n, n.bearing)
    return (
        math.sin(rel),
        math.cos(rel),
        min(10, n.distance / 10000),
        n.remaining / max(1, n.total),
        (a.altitude - n.floor) / 1000,
        a.gross / 3,
        a.netto / 3,
        a.tas / 30 - 1,
        a.bank / math.radians(60),
        a.yaw_rate / 0.3,
        1 - a.tick / n.deadline,
        float(n.started),
        along / 10,
        cross / 10,
        *(frame.clouds or (0.0,) * 49),
    )


class Sensors:
    names = (
        "gps_along",
        "gps_across",
        "energy_height",
        "atmo_fresh",
        "atmo_age",
        "cloud_available",
    )

    def read(self, f):
        a = f.panel
        v, c = project(a.gps_e, a.gps_n, f.nav.bearing)
        return (
            v / 40,
            c / 40,
            (a.altitude - f.nav.floor + (a.tas**2 - 24**2) / 19.62) / 1000,
            float(a.sample_tick == a.tick),
            (a.tick - a.sample_tick) / 10,
            float(bool(f.clouds)),
        )


class Filter:
    names = (
        "filtered_netto",
        "netto_trend",
        "innovation",
        "wind_along_filtered",
        "wind_across_filtered",
    )

    def __init__(self):
        self.kf = Vario()
        self.last = None

    def read(self, f):
        a = f.panel
        if self.last != a.sample_tick:
            if self.last is None or a.sample_tick > self.last + 1:
                # Restart the fixed-rate filter after an outage. Do not consume a stale reading twice.
                self.kf = Vario()
                self.kf.w = self.kf.z = a.netto
                self.wx, self.wy = a.wind_e, a.wind_n
            self.wx += 0.15 * (a.wind_e - self.wx)
            self.wy += 0.15 * (a.wind_n - self.wy)
            self.lift, self.trend, _, self.innovation = self.kf.update(a.netto)
            self.last = a.sample_tick
        u, v = project(self.wx, self.wy, f.nav.bearing)
        return self.lift / 3, self.trend, self.innovation, u / 10, v / 10


class Thermal:
    names = ("core_forward", "core_right", "core_weight", "mean_gross", "turn_fraction")

    def __init__(self):
        self.history = deque(maxlen=32)
        self.wind = 0j

    def read(self, f):
        a = f.panel
        here = complex(a.east, a.north) - self.wind
        self.wind += complex(a.wind_e, a.wind_n)
        fresh = a.sample_tick == a.tick
        self.history.append(
            (
                here,
                max(0.0, a.netto - 0.35) ** 2 if fresh else 0,
                a.gross if fresh else None,
                a.yaw_rate,
            )
        )
        total = sum(p[1] for p in self.history)
        delta = sum((p - here) * w for p, w, _, _ in self.history) / max(total, 0.1)
        x, y = project(delta.real, delta.imag, a.heading)
        gross = [p[2] for p in self.history if p[2] is not None]
        return (
            x / 300,
            y / 300,
            min(1, total / 10),
            sum(gross) / max(1, len(gross)) / 3,
            sum(p[3] for p in self.history) / math.tau,
        )


class Performance:
    names = (
        "mc_tas",
        "mc_feasible",
        "expected_climb",
        "wp_margin",
        "finish_margin",
        "glide_feasible",
        "outbound_sin",
        "outbound_cos",
        "next_leg_length",
    )

    def __init__(self, polar):
        self.polar = polar
        self.sink = dict(polar)[24]
        self.climb = 1.0

    def read(self, f):
        a, n = f.panel, f.nav
        if a.sample_tick == a.tick and abs(a.bank) > 0.4 and a.gross > 0.2:
            self.climb += 0.025 * (min(4, a.gross) - self.climb)
        along, cross = project(a.wind_e, a.wind_n, n.bearing)
        speed = mc(self.polar, along, cross, self.climb)
        margin = a.altitude - n.floor - 150 + (a.tas**2 - 24**2) / 19.62
        feasible = True
        for i, (length, bearing) in enumerate(((n.distance, n.bearing), *n.legs)):
            if i == len(n.legs):
                length = max(0, length - n.finish_radius)
            u, v = project(a.wind_e, a.wind_n, bearing)
            ground = math.sqrt(max(0, 24**2 - v**2)) + u
            if length and (abs(v) >= 24 or ground <= 0):
                feasible = False
                margin = -10000.0
            elif length:
                margin -= length * self.sink / ground
            if i == 0:
                near = margin
        d, b = n.legs[0] if n.legs else (0.0, 0.0)
        return (
            (speed - 24) / 10 if speed else 0.0,
            float(speed > 0),
            self.climb / 3,
            near / 1000,
            margin / 1000,
            float(feasible),
            math.sin(b - n.bearing) if d else 0.0,
            math.cos(b - n.bearing) if d else 0.0,
            d / 30000,
        )


# Register a factory taking the declared polar and returning a fresh per-episode calculator.
# Each calculator declares stable channel names and implements read(Frame).
GROUPS = {
    "sensors": lambda polar: Sensors(),
    "filter": lambda polar: Filter(),
    "thermal": lambda polar: Thermal(),
    "performance": Performance,
}


class Pipeline:
    def __init__(self, polar, groups):
        selected = tuple(groups)
        if len(set(selected)) != len(selected) or set(selected) - GROUPS.keys():
            raise ValueError(f"Unknown or repeated feature group: {selected}")
        self.polar = tuple(polar)
        self.groups = tuple(g for g in GROUPS if g in selected)
        self.reset()
        self.names = BASE + tuple(k for _, block in self.blocks for k in block.names)
        if len(set(self.names)) != len(self.names):
            raise ValueError("Duplicate channel name")

    def reset(self):
        self.blocks = [(g, factory(self.polar)) for g, factory in GROUPS.items()]
        self.tick = self.stamp = None

    def observe(self, frame):
        a = frame.panel
        if not 0 <= a.sample_tick <= a.tick or (
            self.tick is not None and (a.tick != self.tick + 1 or a.sample_tick < self.stamp)
        ):
            raise ValueError("Expected consecutive 1 Hz frames with causal atmospheric samples")
        if len(frame.clouds) not in (0, 49):
            raise ValueError("Expected 49 visual cells or an unavailable feed")
        values = list(base(frame))
        for group, block in self.blocks:
            if group in self.groups:
                result = block.read(frame)
                if len(result) != len(block.names):
                    raise ValueError(f"Incorrect channel count in {group}")
                values.extend(result)
            else:
                values.extend([0.0] * len(block.names))
        arr = np.asarray(values, dtype=np.float32)
        if arr.shape != (len(self.names),) or not np.isfinite(arr).all():
            raise ValueError("Invalid cockpit observation")
        self.tick, self.stamp = a.tick, a.sample_tick
        return arr.clip(-10, 10)
