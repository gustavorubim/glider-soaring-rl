"""Single simulator boundary for the autonomous policy. All action handling is inherited."""

import math

import gymnasium as gym
import numpy as np
from pilot_inputs import Frame, Instruments, Navigation, Pipeline

from soaring_rl.envs.clouds import cloud_map
from soaring_rl.envs.glider_dynamics import GliderDynamics


def declared_polar():
    # Never read the current aircraft's hidden, potentially degraded coefficients.
    nominal = GliderDynamics()
    return tuple((v, nominal.get_sink_rate(v, 0.0)) for v in range(24, 35, 2))


class PilotPanel(gym.ObservationWrapper):
    def __init__(self, env, *, groups, visual=True, outages=False):
        if env is not env.unwrapped:
            raise ValueError("Autonomous pilot requires a direct connection to the simulator")
        super().__init__(env)
        self.pipeline = Pipeline(declared_polar(), groups)
        self.visual = visual
        self.outages = outages
        self.rng = None
        self.observation_space = gym.spaces.Box(
            -10.0, 10.0, (len(self.pipeline.names),), np.float32
        )

    def reset(self, *, seed=None, **kwargs):
        if self.rng is None or seed is not None:
            seq = np.random.SeedSequence([seed, 12976]) if seed is not None else None
            self.rng = np.random.default_rng(seq)
        self.pipeline.reset()
        self.atmosphere = None
        _, info = self.env.reset(seed=seed, **kwargs)
        e = self.env
        if (
            e.dt != 1
            or not e.changing_sky
            or e.lift_sensor != "vario"
            or e.wind_sensor != "estimate"
        ):
            raise ValueError("Expected 1 Hz changing weather, simulated vario and estimated wind")
        points = e.task.waypoints
        self.legs = tuple(
            (math.hypot(b.x - a.x, b.y - a.y), math.atan2(b.x - a.x, b.y - a.y))
            for a, b in zip(points, points[1:])
        )
        return self.observation(None), info

    def observation(self, observation):
        # Discard the simulator's unrestricted observation. Draw noise independently of physics.
        e = self.env
        s = e.state
        t = e.step_count
        dx, dy, dh, dv, db, dr, de, dn = self.rng.standard_normal(8)
        x, y = s.x + 3 * dx, s.y + 3 * dy
        h = s.heading + 0.035 * dh
        if self.atmosphere is None or not self.outages or not 25 <= t % 90 < 30:
            self.atmosphere = (e.pilot_climb, e.sensed_lift, *e.sensed_wind(e.pilot_altitude), t)
        panel = Instruments(
            t,
            x,
            y,
            e.pilot_altitude,
            s.airspeed + 0.35 * dv,
            h,
            s.bank + 0.018 * db,
            s.yaw_rate + 0.009 * dr,
            s.vx + 0.17 * de,
            s.vy + 0.17 * dn,
            *self.atmosphere,
        )
        task = e.task
        nav = task.get_nav_info(x, y)
        route = Navigation(
            nav["bearing_to_wp"],
            nav["dist_to_wp"],
            task.distance_to_go(x, y),
            task.total_distance,
            task.started,
            e.max_time,
            e.min_altitude,
            self.legs[task.current_waypoint_idx :],
            task.waypoints[-1].radius,
        )
        visual = ()
        if self.visual:
            visual = tuple(
                cloud_map(
                    e.cues, *e.field_xy(x, y), h, e.thermals.bounds if e.thermal_drift else None
                )
            )
        self.frame = Frame(panel, route, visual)
        return self.pipeline.observe(self.frame)
