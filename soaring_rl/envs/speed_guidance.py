"""Optional cruise and final-glide guidance for the simulated ASK-21."""

import math

import gymnasium as gym
import numpy as np


class SpeedGuidance(gym.ActionWrapper):
    """Let the learned pilot find and centre lift until a direct glide is affordable."""

    def __init__(self, env, mode, reserve_margin=150.0):
        super().__init__(env)
        if mode not in ("final", "cruise") or reserve_margin <= 0:
            raise ValueError("expected final or cruise guidance and a positive reserve")
        self.mode = mode
        self.reserve_alt = env.unwrapped.min_altitude + reserve_margin
        glider = env.unwrapped.glider
        self.speeds = [
            (v, glider.get_sink_rate(v, 0.0)) for v in (34.0, 32.0, 30.0, 28.0, 26.0, 24.0)
        ]
        self.final_active = self.cruise_active = False

    def reset(self, **kwargs):
        self.final_active = self.cruise_active = False
        return super().reset(**kwargs)

    @staticmethod
    def track_command(heading, bearing, crosswind, speed, best_ld_speed):
        desired = bearing - math.asin(max(-1.0, min(1.0, crosswind / speed)))
        error = math.atan2(math.sin(desired - heading), math.cos(desired - heading))
        bank = max(-0.65, min(0.65, 1.3 * error))
        return np.array([bank, (speed - best_ld_speed) / 10.0], dtype=np.float32)

    def action(self, action):
        e = self.unwrapped
        task, state = e.task, e.state
        wp = task.current_waypoint
        if not task.started or wp is None:
            return action
        reserve = state.alt - self.reserve_alt
        # Hysteresis leaves the RL pilot in charge of low-altitude recovery.
        if self.mode == "cruise":
            self.cruise_active = reserve >= (600.0 if self.cruise_active else 950.0)
        if not wp.is_finish and not self.cruise_active:
            return action
        dx, dy = wp.x - state.x, wp.y - state.y
        bearing = math.atan2(dx, dy)
        wx, wy = e.sensed_wind(state.alt)
        sn, cs = math.sin(bearing), math.cos(bearing)
        along, cross = wx * sn + wy * cs, wx * cs - wy * sn
        if wp.is_finish:
            # Finish cylinder entry, plus 250 m of travel for the initial turn.
            distance = max(0.0, math.hypot(dx, dy) - wp.radius) + 250.0
            # Keep a buffer for wind error and sink beyond the still-air polar.
            budget = reserve - (80.0 if self.final_active else 150.0)
            for speed, sink in self.speeds:
                if abs(cross) >= speed:
                    continue
                groundspeed = math.sqrt(speed**2 - cross**2) + along - 1.0
                if groundspeed > 0 and distance * (sink + 0.12) <= budget * groundspeed:
                    self.final_active = True
                    return self.track_command(
                        state.heading, bearing, cross, speed, e.glider.V_BEST_LD
                    )
            self.final_active = False
        if self.cruise_active:
            return self.track_command(state.heading, bearing, cross, 30.0, e.glider.V_BEST_LD)
        return action
