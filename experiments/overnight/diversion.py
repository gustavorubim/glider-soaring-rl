"""Training teacher for a bounded search detour using the pilot's observed cloud raster."""

import math

import numpy as np


class LiftDiversion:
    """Use only one egocentric instrument frame and causal dead reckoning."""

    def __init__(self, broad=False):
        self.broad = broad
        self.heading = self.x = self.y = 0.0
        self.quiet = self.cooldown = self.ttl = self.tick = 0
        self.dest = None
        self.visited = []
        self.forward, self.right = np.meshgrid(
            np.arange(7) * 1500.0 - 1500.0, (np.arange(7) - 3) * 1500.0, indexing="ij"
        )

    def choose(self, frame):
        rel = math.atan2(frame[0], frame[1])
        along = self.forward * math.cos(rel) + self.right * math.sin(rel)
        lateral = self.right * math.cos(rel) - self.forward * math.sin(rel)
        dist = np.hypot(self.forward, self.right)
        limit = min(6500.0, max(0.0, (frame[4] * 1000.0 - 180.0) * 23.0))
        feasible = (
            (along > 650.0)
            & (dist < limit)
            & (dist > 700.0)
            & (np.abs(np.arctan2(lateral, along)) < math.radians(62 if self.broad else 44))
        )
        grid = np.asarray(frame[14:63]).reshape(7, 7)
        on_course = feasible & (np.abs(lateral) < 800.0)
        direct = grid[on_course].max(initial=0.0)
        adjusted = grid - 0.09 * dist / 6000.0 - 0.10 * np.abs(lateral) / 4000.0
        eligible = (
            feasible
            & (np.abs(lateral) >= 800.0)
            & (adjusted > direct + (0.035 if self.broad else 0.09))
        )
        for k in np.argsort(-np.where(eligible, adjusted, -1.0).ravel()):
            i, j = divmod(int(k), 7)
            if not eligible[i, j]:
                break
            forward, right = self.forward[i, j], self.right[i, j]
            sn, cs = math.sin(self.heading), math.cos(self.heading)
            target = (self.x + forward * sn + right * cs, self.y + forward * cs - right * sn)
            if any(math.hypot(target[0] - x, target[1] - y) < 1200 for x, y, _ in self.visited):
                continue
            return target, max(40, min(210, round(1.25 * dist[i, j] / 25.0)))
        return None, 0

    def action(self, base, frame):
        self.tick += 1
        self.heading += float(frame[9]) * 0.3
        speed = float(np.clip((frame[7] + 1.0) * 30.0, 12.0, 40.0))
        self.x += speed * math.sin(self.heading)
        self.y += speed * math.cos(self.heading)
        self.visited = [v for v in self.visited if self.tick - v[2] < 300]
        netto = 3 * float(frame[6])
        gross = 3 * float(frame[-6])
        self.quiet = self.quiet + 1 if netto < 0.65 and gross < 0.1 else 0
        self.cooldown = max(0, self.cooldown - 1)
        height = float(frame[4]) * 1000.0
        if self.dest:
            dist = math.hypot(self.dest[0] - self.x, self.dest[1] - self.y)
            self.ttl -= 1
            useful = netto > 0.75 or gross > 0.20
            if (
                useful
                or self.ttl <= 0
                or dist < 400
                or height < 195
                or dist > max(0.0, height - 100.0) * 24.0
            ):
                self.visited.append((*self.dest, self.tick))
                self.dest = None
                self.cooldown = 70
                self.quiet = 0
        if self.dest is None and self.cooldown == 0 and self.quiet >= 18 and self.tick % 5 == 0:
            if (
                240 < height < (1000 if self.broad else 800)
                and abs(frame[8]) < 0.30
                and frame[11] > 0.5
            ):
                self.dest, self.ttl = self.choose(frame)
        if self.dest is None:
            return base
        desired = math.atan2(self.dest[0] - self.x, self.dest[1] - self.y)
        error = math.remainder(desired - self.heading, 2 * math.pi)
        return np.array([np.clip(1.2 * error, -0.56, 0.56), 0.1], dtype=np.float32)
