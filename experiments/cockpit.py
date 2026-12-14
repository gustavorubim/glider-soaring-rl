"""Clocked cockpit interface. Only declared configuration and received measurements enter here."""

import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np
from fc_instruments import Vario
from pilot_inputs import BASE, Frame, Instruments, Navigation, base, project

# Channels in one timestamped group are valid or missing together. Ages are seconds.
SCHEMA = "cockpit/1"
TTL = {"gps": 2, "air": 2, "vario": 2, "wind": 8, "setting": 15, "cloud": 1}
FIELDS = {"gps": 4, "air": 5, "vario": 2, "wind": 2, "setting": 4, "cloud": 49}
ARMS = ("m0", "m1", "m2", "m3", "thermal", "visual")
BLOCKS = {
    "health": tuple(k + s for k in TTL for s in ("_valid", "_age"))
    + ("gps_along", "gps_cross", "energy_height", "wind_residual_e", "wind_residual_n"),
    "ring": ("mc", "mc_auto", "bugs_clean", "water_l"),
    "polar": (
        "stf",
        "head_correction",
        "ground",
        "near",
        "finish",
        "can_track",
        "mc0_finish",
        "can_track_mc0",
        "speed_error",
    ),
    "climbs": ("climb_mean", "climb_sd", "turns", "last_climb_age"),
    "center": (
        "netto_filter",
        "trend",
        "innovation",
        "core_ahead",
        "core_right",
        "weight",
        "mean_te",
        "turns_signed",
        "wind_along",
        "wind_cross",
    ),
}
NAMES = BASE + sum(BLOCKS.values(), ())
WIDTH = len(NAMES)


# east/north metres, MSL m (simulator has a flat zero datum), true radians, SI speeds.
@dataclass(frozen=True, slots=True)
class Packet:
    group: str
    sample: int
    received: int
    values: tuple | None


@dataclass(frozen=True, slots=True)
class Fix:
    tick: int
    nav: Navigation
    packets: tuple
    schema: str = SCHEMA
    datum: str = "MSL"
    source: str = "simulation"
    flight: str = "sim"

    def encode(self):
        return json.dumps(asdict(self), allow_nan=False)

    @classmethod
    def decode(cls, line):
        d = json.loads(line)
        if d.get("schema") != SCHEMA or d.get("datum") != "MSL":
            raise ValueError("Unsupported schema or height datum")
        d["nav"]["legs"] = tuple(map(tuple, d["nav"]["legs"]))
        d["nav"] = Navigation(**d["nav"])
        d["packets"] = tuple(
            Packet(
                p["group"],
                p["sample"],
                p["received"],
                None if p["values"] is None else tuple(p["values"]),
            )
            for p in d["packets"]
        )
        return cls(**d)


class Receiver:
    def __init__(self):
        self.latest = {}
        self.previous = None
        self.origin = None

    def receive(self, fix):
        t = fix.tick
        if fix.schema != SCHEMA or fix.datum != "MSL" or not isinstance(t, int) or t < 0:
            raise ValueError("Incompatible cockpit fix")
        if self.previous is not None and (
            t != self.previous + 1 or (fix.source, fix.flight) != self.origin
        ):
            raise ValueError("Reset for new source, gap or clock discontinuity")
        fresh = set()
        for p in fix.packets:
            k = p.group
            if k not in TTL or not 0 <= p.sample <= p.received <= t:
                raise ValueError("Invalid packet time or channel")
            if p.values is not None and (
                len(p.values) != FIELDS[k] or not all(math.isfinite(v) for v in p.values)
            ):
                raise ValueError("Malformed packet")
            if k == "setting" and p.values is not None:
                mc, mode, clean, water = p.values
                if not (0 <= mc <= 10 and mode in (0, 1) and 0 < clean <= 1 and 0 <= water <= 500):
                    raise ValueError("Invalid flight computer setting")
            old = self.latest.get(k)
            if old and p.sample <= old.sample:
                continue
            self.latest[k] = p
            if p.values is not None and t - p.sample <= TTL[k]:
                fresh.add(k)
        self.previous = t
        self.origin = (fix.source, fix.flight)
        valid = {}
        ages = []
        for k, limit in TTL.items():
            p = self.latest.get(k)
            age = t - p.sample if p else 2 * limit
            if p and p.values is not None and age <= limit:
                valid[k] = p.values
            ages.extend([float(k in valid), min(2, age / limit)])
        return valid, fresh.intersection(valid), ages


@lru_cache
def nominal():
    from soaring_rl.envs.glider_dynamics import GliderDynamics

    plane = GliderDynamics()
    v = [20, 27, 34]
    return tuple(map(float, np.polyfit(v, [plane.get_sink_rate(i, 0) for i in v], 2)))


@lru_cache(maxsize=32)
def polar(clean=1.0, water=0.0):
    if not (0 < clean <= 1 and 0 <= water <= 500):
        raise ValueError("Invalid loading")
    a, b, c = nominal()
    k = math.sqrt((500 + water) / 500)
    return a / (k * clean), b / clean, c * k / clean


def speed(coeff, mc, tail, cross):
    """Minimize (sink + MC)/along-track groundspeed within the simulated cruise envelope."""
    if not all(map(math.isfinite, (mc, tail, cross))) or mc < 0:
        raise ValueError("Invalid MC or wind")
    a, b, c = coeff
    q = cross * cross
    if q >= 34**2 or math.sqrt(34**2 - q) + tail <= 0:
        return None
    lo = max(20, math.sqrt(q + max(0, -tail) ** 2))
    hi = 34.0
    if abs(cross) < 1e-8:
        v = min(hi, max(lo, -tail + math.sqrt(max(0, tail**2 + (mc + c - b * tail) / a))))
    else:
        # The derivative changes sign at most once for convex positive sink.
        for _ in range(12):
            v = (lo + hi) / 2
            h = math.sqrt(v * v - q)
            if (2 * a * v + b) * (h + tail) * h < ((a * v + b) * v + c + mc) * v:
                lo = v
            else:
                hi = v
        v = (lo + hi) / 2
    g = math.sqrt(v * v - q) + tail
    if g <= 0:
        return None
    return v, g, (a * v + b) * v + c


def glide(nav, height, tas, wind, coeff, mc, reserve=300.0):
    """Flat ground, no lift, constant estimated wind. Return margins at 24 m/s arrival."""
    margin = height - reserve + (tas**2 - 24**2) / 19.62
    first = None
    for i, (length, bearing) in enumerate(((nav.distance, nav.bearing), *nav.legs)):
        if i == len(nav.legs):
            length = max(0, length - nav.finish_radius)
        u, v = project(*wind, bearing)
        plan = speed(coeff, mc, u, v)
        if plan is None and length:
            return first, None
        if plan is not None:
            cruise, ground, sink = plan
            margin -= length * sink / ground
            if i == 0:
                first = (cruise, -math.asin(v / cruise), ground, margin)
    return first, margin


class InstrumentsV1:
    """State belongs to one flight. Reconstruct the same instrument outputs from JSONL or simulation."""

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.names = NAMES
        self.reset()

    def reset(self):
        self.bus = Receiver()
        self.vario = Vario()
        self.last = None
        self.drift = 0j
        self.ring = deque(maxlen=32)
        self.climbs = deque(maxlen=12)
        self.turn = self.gain = self.n = 0
        self.last_turn = None
        self.wind = None
        self.display = {}

    def estimate(self, t, a, valid, fresh):
        # Estimate drift from independent GPS/air data and the reported wind.
        if "wind" in valid and ("wind" in fresh or self.wind is None):
            w = complex(a.wind_e, a.wind_n)
            self.wind = w if self.wind is None else self.wind + 0.25 * (w - self.wind)
        if "wind" not in valid:
            self.wind = None
        residual = 0j
        if "air" in valid and "gps" in valid and self.wind is not None:
            w = complex(
                a.gps_e - a.tas * math.sin(a.heading), a.gps_n - a.tas * math.cos(a.heading)
            )
            residual = w - self.wind
            if {"gps", "air"} <= fresh and abs(residual) < 8:
                self.wind += 0.08 * residual
        self.drift += self.wind or 0j
        if "vario" in fresh:
            if self.last is None or a.sample_tick != self.last + 1:
                self.vario = Vario()
                self.vario.w = self.vario.z = a.netto
            self.last = a.sample_tick
            self.filtered = self.vario.update(a.netto)
        if not {"vario", "air", "gps"} <= fresh or self.wind is None or a.sample_tick != t:
            self.turn = self.gain = self.n = 0
            self.ring.clear()
        else:
            self.ring.append(
                (
                    complex(a.east, a.north) - self.drift,
                    max(0, a.netto - 0.35) ** 2,
                    a.gross,
                    a.yaw_rate,
                )
            )
            if abs(a.bank) < math.radians(15) or self.turn * a.yaw_rate < 0:
                self.turn = self.gain = self.n = 0
            else:
                self.turn += a.yaw_rate
                self.gain += a.gross
                self.n += 1
                if abs(self.turn) >= math.tau:
                    self.climbs.append(min(5, max(0, self.gain / self.n)))
                    self.last_turn = t
                    self.turn = self.gain = self.n = 0
        # Two pseudo-observations keep an explicit broad prior on sparse days.
        samples = (0.0, 2.0, *self.climbs)
        mean = sum(samples) / len(samples)
        sd = math.sqrt(sum((v - mean) ** 2 for v in samples) / len(samples))
        return residual, (
            mean / 3,
            sd / 2,
            len(self.climbs) / 12,
            min(2, (t - self.last_turn) / 600) if self.last_turn is not None else 2,
        )

    def observe(self, fix):
        t, n = fix.tick, fix.nav
        valid, fresh, ages = self.bus.receive(fix)
        x, y, east, north = valid.get("gps", (0, 0, 0, 0))
        h, v, heading, bank, yaw = valid.get("air", (n.floor, 30, n.bearing, 0, 0))
        te, netto = valid.get("vario", (0, 0))
        we, wn = valid.get("wind", (0, 0))
        stamp = self.bus.latest["vario"].sample if "vario" in valid else t
        a = Instruments(t, x, y, h, v, heading, bank, yaw, east, north, te, netto, we, wn, stamp)
        clouds = valid.get("cloud", ()) if self.arm == "visual" else ()
        if not clouds:
            ages[-2:] = [0.0, 2.0]
        values = list(base(Frame(a, n, clouds)))
        if "air" not in valid:
            values[0:2] = [0, 0]
        residual, history = self.estimate(t, a, valid, fresh)
        u, cross = project(east, north, n.bearing)
        energy = (h - n.floor + (v * v - 24**2) / 19.62) / 1000 if "air" in valid else 0
        values.extend([*ages, u / 40, cross / 40, energy, residual.real / 5, residual.imag / 5])
        if self.arm == "m0":
            values[63 + 8 : 63 + 10] = [0.0, 0.0]
        setting = valid.get("setting") if self.arm != "m0" else None
        ring = performance = center = ()
        self.display = {
            "mc": None,
            "stf": None,
            "near": None,
            "finish": None,
            "mc0_finish": None,
            "mean": history[0] * 3,
            "sd": history[1] * 2,
        }
        if setting:
            mc, auto, clean, water = setting
            ring = (mc / 3, auto, clean, water / 100)
            self.display["mc"] = mc
            if self.arm != "m1" and self.wind is not None and {"air", "gps"} <= valid.keys():
                args = (n, h, v, (self.wind.real, self.wind.imag), polar(clean, water))
                first, margin = glide(*args, mc)
                _, zero = glide(*args, 0) if mc else (first, margin)
                stf, crab, ground, near = first or (0, 0, 0, None)
                self.display.update(stf=stf or None, near=near, finish=margin, mc0_finish=zero)
                performance = (
                    (stf - 24) / 10 if stf else 0,
                    crab,
                    ground / 40,
                    (near or 0) / 1000,
                    (margin or 0) / 1000,
                    float(margin is not None),
                    (zero or 0) / 1000,
                    float(zero is not None),
                    (stf - v) / 10 if stf else 0,
                )
        if self.arm in ("thermal", "visual"):
            w, dw, _, err = self.filtered if "vario" in valid else (0, 0, 0, 0)
            total = sum(p[1] for p in self.ring)
            delta = sum((p[0] - complex(x, y) + self.drift) * p[1] for p in self.ring) / max(
                0.1, total
            )
            dx, dy = project(delta.real, delta.imag, heading)
            along, side = (
                project(self.wind.real, self.wind.imag, n.bearing)
                if self.wind is not None
                else (0, 0)
            )
            center = (
                w / 3,
                dw,
                err,
                dx / 300,
                dy / 300,
                min(1, total / 10),
                sum(p[2] for p in self.ring) / max(len(self.ring), 1) / 3,
                sum(p[3] for p in self.ring) / math.tau,
                along / 10,
                side / 10,
            )
        for k, data in (
            ("ring", ring),
            ("polar", performance),
            ("climbs", history if self.arm in ("m3", "thermal", "visual") else ()),
            ("center", center),
        ):
            values.extend(data or (0.0,) * len(BLOCKS[k]))
        arr = np.asarray(values, np.float32)
        if arr.shape != (WIDTH,) or not np.isfinite(arr).all():
            raise ValueError("Invalid cockpit vector")
        return arr.clip(-10, 10)
