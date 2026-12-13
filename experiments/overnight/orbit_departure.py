"""Leave a demonstrably weak completed turn only with indicated height and an onward cue."""

import math

import numpy as np

from soaring_rl.envs.glider_dynamics import GliderDynamics


class OrbitDeparture:
    def __init__(self, turns):
        if turns not in (1, 2):
            raise ValueError("expected one or two weak revolutions")
        self.required = turns
        self.forward, self.right = np.meshgrid(
            np.arange(7) * 1500.0 - 1500.0, (np.arange(7) - 3) * 1500.0, indexing="ij"
        )
        self.direction = 0
        self.angle = 0.0
        self.start_energy = 0.0
        self.previous_energy = None
        self.seconds = 0
        self.weak = 0
        self.good_climb = 1.0
        self.remaining = 0
        self.cooldown = 0
        self.completed_turns = 0
        self.weak_turns = 0
        self.exits = 0

    def onward_cue(self, f):
        # Rotate the displayed raster into the direction of the next waypoint.
        along = self.forward * f[1] + self.right * f[0]
        across = self.right * f[1] - self.forward * f[0]
        dist = np.hypot(self.forward, self.right)
        available = max(0.0, (1000 * float(f[4]) - 300.0) * 20.0)
        valid = (along >= 1000) & (np.abs(across) <= 0.55 * along) & (dist <= min(6500, available))
        return bool(np.any(np.asarray(f[14:63]).reshape(7, 7)[valid] > 0.18))

    def action(self, base, f):
        height = 1000 * float(f[4])
        speed = 30 * (1 + float(f[7]))
        energy = height + speed * speed / (2 * 9.81)
        previous = energy if self.previous_energy is None else self.previous_energy
        self.previous_energy = energy
        yaw = 0.3 * float(f[9])
        direction = int(np.sign(yaw)) if abs(float(f[8])) >= 0.25 else 0
        self.cooldown = max(0, self.cooldown - 1)
        if direction != self.direction or not direction:
            self.angle = 0.0
            self.seconds = 0
            self.weak = 0
            self.start_energy = energy
        self.direction = direction
        if direction:
            if self.seconds == 0:
                self.start_energy = previous
            self.angle += abs(yaw)
            self.seconds += 1
            if self.angle >= 2 * math.pi:
                rate = (energy - self.start_energy) / self.seconds
                threshold = float(np.clip(0.45 * self.good_climb, 0.25, 0.75))
                self.completed_turns += 1
                if rate < threshold:
                    self.weak += 1
                    self.weak_turns += 1
                else:
                    self.weak = 0
                    self.good_climb = 0.8 * self.good_climb + 0.2 * min(3.0, max(0.4, rate))
                if (
                    self.weak >= self.required
                    and not self.cooldown
                    and not self.remaining
                    and self.exits < 3
                    and f[11] > 0.5
                    and height > 650
                    and 3 * float(f[-6]) < threshold + 0.25
                    and self.onward_cue(f)
                ):
                    self.remaining = 35
                    self.exits += 1
                    self.weak = 0
                self.angle = 0.0
                self.seconds = 0
        if not self.remaining:
            return base
        if height < 500 or (self.remaining < 25 and 3 * float(f[-6]) > 1.0):
            self.remaining = 0
            self.cooldown = 180
            return base
        self.remaining -= 1
        if self.remaining == 0:
            self.cooldown = 180
        airspeed = 27.0
        rel = math.atan2(f[0], f[1]) - math.asin(float(np.clip(10 * f[13] / airspeed, -0.95, 0.95)))
        error = math.remainder(rel, 2 * math.pi)
        return np.array(
            [np.clip(1.3 * error, -0.65, 0.65), (airspeed - GliderDynamics.V_BEST_LD) / 10],
            np.float32,
        )
