"""Pitch-only experimental teacher using indicated lift, a nominal polar and course wind."""

import math

import numpy as np

from soaring_rl.envs.glider_dynamics import GliderDynamics


class CruiseSpeed:
    def __init__(self, mode):
        if mode not in ("range_speed", "maccready_speed"):
            raise ValueError("unknown speed rule")
        self.mode = mode
        self.recent_climb = 1.0
        self.quiet = 0
        self.climb_streak = 0
        self.netto = 0.0
        glider = GliderDynamics()
        self.speeds = np.arange(glider.V_STALL + 2, glider.V_BEST_LD + 10.01, 1.0)
        self.sink = np.asarray([glider.get_sink_rate(float(v), 0.0) for v in self.speeds])

    def best_speed(self, along, cross, air_vertical, expected):
        # Time per ground kilometre includes the time to replace lost height in the next climb.
        ground = np.sqrt(np.maximum(0.0, self.speeds**2 - cross**2)) + along
        usable = (np.abs(cross) < self.speeds) & (ground > 1.0)
        if not usable.any():
            return None
        loss = np.maximum(0.12, self.sink - air_vertical)
        efficiency = np.where(usable, ground / (loss + expected), -np.inf)
        return float(self.speeds[np.argmax(efficiency)])

    def action(self, base, frame):
        bank_deg = abs(float(frame[8])) * 60
        gross = float(frame[5]) * 3
        net = float(frame[6]) * 3
        self.netto += 0.15 * (net - self.netto)
        self.climb_streak = self.climb_streak + 1 if bank_deg > 20 and gross > 0.25 else 0
        self.quiet += 1
        if self.climb_streak >= 12:
            self.recent_climb += (min(3.0, gross) - self.recent_climb) / 45
            self.quiet = 0
        clearance = 1000 * float(frame[4])
        if (
            frame[11] < 0.5
            or bank_deg > 12
            or abs(base[0]) > 0.28
            or frame[1] < math.cos(math.radians(25))
            or clearance < 400
            or self.netto > 0.75
        ):
            return base
        expected = vertical = 0.0
        if self.mode == "maccready_speed":
            reserve = float(np.clip((clearance - 350) / 650, 0, 1))
            confidence = math.exp(-max(0, self.quiet - 180) / 500)
            expected = reserve * (0.30 + confidence * max(0, self.recent_climb - 0.30))
            vertical = float(np.clip(self.netto, -2.0, 0.7))
        speed = self.best_speed(10 * float(frame[12]), 10 * float(frame[13]), vertical, expected)
        if speed is None:
            return base
        action = base.copy()
        target = (speed - GliderDynamics.V_BEST_LD) / 10
        action[1] = float(np.clip(0.25 * base[1] + 0.75 * target, -1, 1))
        return action
