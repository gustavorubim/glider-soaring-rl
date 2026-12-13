"""Energy-aware exits and wind-priced legs for the simulator's Hybrid pilot."""

import math
from collections import deque

import numpy as np
from flight_confirm import Combined

from soaring_rl.envs.clouds import CELL_M, FWD0_M, GRID, cloud_map
from soaring_rl.envs.speed_guidance import SpeedGuidance

ARMS = ("hybrid", "leave", "route", "both", "cloud")
MODES = ("Hybrid", "Tracker", "Guidance", "Depart", "Plan", "Diversion")
EXTRA = "mode margin rate peak speed_choice exit_trigger".split()


def glide_cost(length, along, cross, speed, sink):
    """Height cost including a wind allowance and extra sink between climbs."""
    ground = math.sqrt(max(0, speed**2 - cross**2)) + along - 0.5
    if ground <= 1 or abs(cross) >= speed:
        return math.inf
    return length * (sink + 0.065) / ground


def schedule(legs, polar, energy, holding=False):
    """Price each leg in the sensed wind, retaining a reserve for later legs and turns."""
    future = 0.0
    for length, along, cross in legs[1:]:
        future += min(glide_cost(length, along, cross, v, sink) for v, sink in polar) + 28
    budget = energy - future - (385 if holding else 425)
    costs = [(v, glide_cost(*legs[0], v, sink) + (v * v - 24**2) / 19.62) for v, sink in polar]
    margin = budget - min(c for _, c in costs)
    return margin, next((v for v, c in costs if c <= budget), 0.0)


class Release:
    """Track energy gain over a complete turn and compare it with the recent best."""

    def __init__(self):
        self.window = deque(maxlen=26)
        self.peak = 0.0
        self.rate = 0.0

    def update(self, alt, speed, heading):
        en = alt + (speed**2 - 24**2) / 19.62
        last = self.window[-1] if self.window else (en, heading, 0)
        yaw = last[2] + math.remainder(heading - last[1], 2 * math.pi)
        self.window.append((en, heading, yaw))
        if len(self.window) < 26:
            return False
        self.rate = (en - self.window[0][0]) / 25
        turning = abs(yaw - self.window[0][2]) >= math.radians(270)
        self.peak = max(self.rate, 0.996 * self.peak) if turning else 0.0
        return turning

    def leave(self, alt, near_margin):
        # An intermediate waypoint is not a landing site. Protect the outbound leg too.
        if alt < 980 or near_margin < 0:
            return False
        floor = min(0.63, 0.18 + 0.00072 * (alt - 980))
        return self.rate < floor and (self.rate < 0.10 or self.rate < 0.67 * self.peak)


def select_cue(grid, heading, bearing, remaining, wind, sink, alt):
    """Choose a nearby visual waypoint only when it offers lift for a small detour."""
    best = None
    score = 0.0
    wx, wy = wind
    for idx in np.flatnonzero(grid > 0.48):
        row, col = divmod(int(idx), GRID)
        fwd, right = FWD0_M + CELL_M * row, CELL_M * (col - GRID // 2)
        length = math.hypot(fwd, right)
        if not 1900 <= length <= min(6500, remaining - 600):
            continue
        course = heading + math.atan2(right, fwd)
        ahead = length * math.cos(course - bearing)
        if ahead < 0.86 * length:
            continue
        detour = (
            length + math.sqrt(max(0, remaining**2 + length**2 - 2 * remaining * ahead)) - remaining
        )
        along = wx * math.sin(course) + wy * math.cos(course)
        cross = wx * math.cos(course) - wy * math.sin(course)
        cost = glide_cost(length, along, cross, 26, sink)
        value = float(grid[idx]) * 28 - detour / 26 - cost / 32 - 5
        if cost < alt - 630 and value > score:
            best = (length * math.sin(course), length * math.cos(course))
            score = value
    return best


class Planner(Combined):
    def __init__(self, guide, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(guide, "hybrid")
        self.variant = arm

    def reset(self, **kwargs):
        self.release = Release()
        self.log = []
        self.plan_speed = 0.0
        self.margin = -1e6
        self.until = self.cooldown = 0
        self.target = None
        self.last_wp = -1
        return super().reset(**kwargs)

    def extra_trace(self):
        return dict(planning=np.asarray(self.log, dtype=float), planning_fields=EXTRA)

    def apply(self, cmd, guided):
        if self.variant == "hybrid":
            return super().apply(cmd, guided)
        e = self.unwrapped
        s = e.state
        wp = e.task.current_waypoint_idx
        w = e.task.current_waypoint
        dx, dy = w.x - s.x, w.y - s.y
        d = math.hypot(dx, dy)
        b = math.atan2(dx, dy)
        wx, wy = e.sensed_wind(s.alt)
        alt = e.pilot_altitude
        tick = len(self.log)
        changed = wp != self.last_wp
        self.last_wp = wp
        if changed or guided:
            self.plan_speed = self.until = 0
            self.target = None
        turning = self.release.update(alt, s.airspeed, s.heading)
        along = wx * math.sin(b) + wy * math.cos(b)
        cross = wx * math.cos(b) - wy * math.sin(b)
        if not guided and wp > 0 and self.variant != "leave" and (changed or tick % 5 == 0):
            legs = [(max(0, d - (w.radius if w.is_finish else 0)) + 220, along, cross)]
            legs.extend(
                (length, wx * u + wy * v, wx * v - wy * u) for length, u, v in self.guide.legs[wp:]
            )
            self.margin, self.plan_speed = schedule(
                legs, self.guide.speeds, alt + (s.airspeed**2 - 24**2) / 19.62, self.plan_speed > 0
            )
        if alt < 350:
            self.plan_speed = 0.0
        trigger = False
        if (
            not guided
            and not self.plan_speed
            and self.variant != "route"
            and wp > 0
            and d > 1200
            and turning
            and tick >= self.cooldown
        ):
            # Check up to 12 km of the current leg, plus the first 4 km beyond a nearby turn.
            cost = glide_cost(min(d, 12000), along, cross, *self.guide.speeds[-1])
            if d < 12000 and wp < len(self.guide.legs):
                length, u, v = self.guide.legs[wp]
                cost += 35 + glide_cost(
                    min(length, 4000), wx * u + wy * v, wx * v - wy * u, *self.guide.speeds[-1]
                )
            if self.release.leave(alt, alt - 570 - cost):
                trigger = True
                self.until = tick + 55
                self.cooldown = tick + 95
                self.target = None
                if self.variant == "cloud":
                    field = e.field_xy(s.x, s.y)
                    visible = cloud_map(
                        e.cues, *field, s.heading, e.thermals.bounds if e.thermal_drift else None
                    )
                    cue = select_cue(
                        visible, s.heading, b, d, (wx, wy), self.guide.speeds[-2][1], alt
                    )
                    if cue:
                        self.target = (s.x + cue[0], s.y + cue[1])
                        self.until = tick + 95
                        self.cooldown = tick + 125
        if d < 750 or alt < 830 or (self.until - tick < 29 and e.sensed_lift > 1.35):
            self.until = 0
        mode = 2 if guided else 0
        speed = 0.0
        if not guided and self.plan_speed:
            speed = self.plan_speed
            mode = 4
            self.until = 0
        elif not guided and tick < self.until:
            mode = 3
            speed = 28.0
            if self.target:
                b = math.atan2(self.target[0] - s.x, self.target[1] - s.y)
                cross = wx * math.cos(b) - wy * math.sin(b)
                mode = 5
        if speed:
            cmd = SpeedGuidance.track_command(s.heading, b, cross, speed, 24.0)
        action = super().apply(cmd, guided or bool(speed))
        if self.assist.elapsed:
            mode = 1
        self.log.append(
            (mode, self.margin, self.release.rate, self.release.peak, speed, int(trigger))
        )
        return action
