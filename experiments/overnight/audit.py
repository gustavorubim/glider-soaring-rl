"""Independent task scoring. Nothing in this module is an input to the policy."""

import hashlib
import math

import gymnasium as gym
import numpy as np


def fingerprint(e, include_wind_profile=True):
    h = hashlib.sha256()
    blocks = [
        [(p.x, p.y, p.radius) for p in e.task.waypoints],
        [
            e.state.x,
            e.state.y,
            e.state.heading,
            e.state.alt,
            e.max_time,
            e.min_altitude,
            e.glider.MASS,
            e.wind.mean_speed,
            e.wind.mean_direction,
        ],
        e.thermals._thermal_x,
        e.thermals._thermal_y,
        e.thermals._thermal_radius,
        e.thermals._thermal_strength,
        e.thermals._thermal_top_alt,
        e.cues.x,
        e.cues.y,
        e.cues.s,
    ]
    if e.changing_sky:
        blocks.extend([e._phase, e._frequency, [e._climb_lag, e._drift_height]])
    if e.sky_profile == "polar":
        blocks.append([e.glider.CD0, e.glider.K])
    if e.sky_profile == "streets":
        blocks.extend([e.thermals.wave, [e.thermals.contrast, e.thermals.amplitude]])
    if include_wind_profile and getattr(e.wind, "sounding_day", None):
        h.update(e.wind.sounding_day.encode())
        if e.wind.measured_wind is not None:
            blocks.extend(e.wind.measured_wind)
    for x in blocks:
        h.update(np.asarray(x, dtype="<f8").tobytes())
    return h.hexdigest()


class AuditedFlight(gym.Wrapper):
    def __init__(self, env, zero_reward=False):
        super().__init__(env)
        self.zero_reward = zero_reward

    def reset(self, **kwargs):
        from speed_eval import FlightMetrics

        obs, info = super().reset(**kwargs)
        e = self.unwrapped
        self.waypoints = [(p.x, p.y, p.radius) for p in e.task.waypoints]
        self.idx = self.steps = 0
        self.fp = fingerprint(e)
        self.twin_fp = fingerprint(e, False) if getattr(e.wind, "sounding_day", None) else None
        self.metrics = FlightMetrics(e.state, e.min_altitude + 150.0)
        self.max_cl = self.residual = self.motion = 0.0
        self.launch_alt = e.state.alt
        return obs, info

    def step(self, action):
        e = self.unwrapped
        old = e.state
        wp = e.task.waypoints[self.idx]
        obs, reward, term, trunc, info = super().step(action)
        s, g = e.state, e.glider
        self.steps += 1
        now = self.steps * e.dt
        if not np.isfinite(obs).all() or not math.isfinite(reward) or not np.isfinite(action).all():
            raise ValueError("non-finite policy or environment values")
        if np.max(np.abs(action)) > 1.000001 or abs(now - info["time"]) > 1e-7:
            raise ValueError("invalid action or episode clock")
        x, y, r = self.waypoints[self.idx]
        below = s.alt < e.min_altitude
        if (
            not below
            and now <= e.max_time
            and math.hypot(s.x - x, s.y - y) <= r
            and (self.idx or s.alt >= e.task.MIN_START_ALT)
        ):
            self.idx += 1
        outcome = None
        if below:
            outcome = "landed_out"
        elif self.idx == len(self.waypoints):
            outcome = "finished"
        elif now >= e.max_time:
            outcome = "timeout"
        if outcome != info.get("outcome") or bool(term) != bool(outcome) or trunc:
            raise ValueError(
                f"independent endpoint mismatch: physical={outcome}, reported={info.get('outcome')}"
            )
        if bool(e.task.finished) != (outcome == "finished") or (
            outcome != "finished" and e.task.current_waypoint_idx != self.idx
        ):
            raise ValueError("ordered turnpoint mismatch")
        self.metrics.step(info, wp, e.dt)
        dx = s.x - old.x - 0.5 * (s.vx + old.vx) * e.dt
        dy = s.y - old.y - 0.5 * (s.vy + old.vy) * e.dt
        if math.hypot(dx, dy) > 1e-6:
            raise ValueError("ground displacement inconsistent with integrated velocity")
        before = math.hypot(old.vx - s.wind_x, old.vy - s.wind_y)
        accel_limit = 0.8 if g.energy_exchange else 2.0
        if abs(s.airspeed - before) > accel_limit * e.dt + 1e-7:
            raise ValueError("airspeed change exceeds the speed-command response")
        expected_turn = g.G * math.tan(s.bank) / s.airspeed if s.airspeed > 1 else 0.0
        if (
            abs(s.yaw_rate - expected_turn) > 1e-7
            or abs(math.remainder(s.heading - old.heading - s.yaw_rate * e.dt, 2 * math.pi)) > 1e-7
        ):
            raise ValueError("heading change inconsistent with aerodynamic turn")
        speed = s.airspeed
        load = 1.0 / math.cos(s.bank)
        cl = g.MASS * g.G * load / (0.5 * g.RHO * speed**2 * g.WING_AREA)
        self.max_cl = max(self.max_cl, cl)
        if cl > g.CL_MAX + 1e-7 or abs(s.bank) > g.MAX_BANK + 1e-8:
            raise ValueError(f"lift envelope exceeded, CL={cl}")
        if g.energy_exchange:
            before = math.hypot(old.vx - s.wind_x, old.vy - s.wind_y)
            sink = (
                (5.0 + (g.V_STALL - speed) * 2.0)
                if speed < g.V_STALL
                else max(0.1, speed * load * (g.CD0 + g.K * cl * cl) / cl)
            )
            expected = e.dt * (e._current_thermal_lift + e.wind._turb_z - sink)
            delta = s.alt - old.alt + (speed**2 - before**2) / (2 * g.G)
            self.residual = max(self.residual, abs(delta - expected))
            if self.residual > 1e-6:
                raise ValueError(f"total-energy budget mismatch {self.residual}")
        self.motion += abs(s.bank - old.bank)
        if outcome:
            self.metrics.end_turn()
            m = self.metrics
            info["audit"] = dict(
                fingerprint=self.fp,
                outcome=outcome,
                seconds=now,
                limit=e.max_time,
                min_alt=m.min_alt,
                safe=int(outcome == "finished" and m.min_alt >= e.min_altitude + 150),
                low_s=m.low_s,
                circle_s=m.circle_s,
                straight_s=m.straight_s,
                climb=e._total_climb,
                km=e.task.total_distance / 1000,
                path_km=m.distance / 1000,
                start_alt=self.launch_alt,
                end_alt=s.alt,
                points=self.idx,
                n_points=len(self.waypoints),
                max_cl=self.max_cl,
                energy_error=self.residual if g.energy_exchange else None,
                bank_travel=self.motion,
                progress=1 - info["distance_to_go"] / info["task_distance"],
                changing=int(e.changing_sky),
                score_time=min(now / e.max_time, 1.0) if outcome == "finished" else 1.0,
            )
        if outcome and getattr(e.wind, "sounding_day", None):
            info["audit"]["sounding_day"] = e.wind.sounding_day
            info["audit"]["wind_twin_fingerprint"] = self.twin_fp
            info["audit"]["wind_1000_mps"] = e.task_meta["wind_speed_1000m"]
        return obs, 0.0 if self.zero_reward else reward, term, trunc, info
