"""Isolated lift tracker. Its only inputs are indicated netto, navigation and wind estimate."""

import math
from collections import deque

import numpy as np


def circle_command(dx, dy, heading, direction, orbit):
    distance = math.hypot(dx, dy)
    # Approach a tangent, then correct toward the requested circle with signed radial feedback.
    tangent = (
        math.asin(orbit / distance)
        if distance > 1.25 * orbit
        else math.pi / 2 - math.atan((distance - orbit) / (0.35 * orbit))
    )
    desired = math.atan2(dx, dy) - direction * tangent
    error = math.atan2(math.sin(desired - heading), math.cos(desired - heading))
    feed = direction * math.atan2(20**2, 9.81 * orbit) if distance < 1.25 * orbit else 0.0
    bank = np.clip(feed + 1.4 * error, -math.pi / 3, math.pi / 3)
    return np.array([bank / (math.pi / 3), -0.4], dtype=np.float32)


class LiftTracker:
    """Test a moving estimate from a short wind-corrected history at 1 Hz."""

    def __init__(self):
        self.history = deque(maxlen=21)
        self.wind = 0j
        self.target = None
        self.direction = 1
        self.misses = self.starts = 0

    def command(self, x, y, heading, netto, wx, wy, base):
        here = complex(x, y) - self.wind
        self.wind += complex(wx, wy)
        self.history.append((here, netto))
        if len(self.history) < 5:
            return base
        history = list(self.history)
        strength = 0.5 * (netto + history[-2][1])
        if self.target is None:
            if strength < 0.65 or history[-2][1] < 0.4:
                return base
            self.starts += 1
            self.direction = 1 if base[0] >= 0 else -1
            self.target = history[-3][0]
        self.misses = self.misses + 1 if strength < 0.28 else 0
        if self.misses >= 16:
            self.target = None
            self.misses = 0
            self.history.clear()
            return base
        # Compensate part of the instrument lag with the two-second trend.
        weighted = 0j
        total = 0.0
        for i in range(3, len(history)):
            recent = (history[i][1] + history[i - 1][1]) / 2
            prior = (history[i - 2][1] + history[i - 3][1]) / 2
            weight = max(0.0, recent + 1.2 * (recent - prior) - 0.3) ** 2
            weighted += history[i - 2][0] * weight
            total += weight
        if total > 0.2:
            self.target += 0.22 * (weighted / total - self.target)
        delta = self.target - here
        return circle_command(delta.real, delta.imag, heading, self.direction, 46)
