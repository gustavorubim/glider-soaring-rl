"""
Gymnasium environment for cross-country soaring.

Main training environment that combines:
- ASK-21 glider dynamics
- Thermal field (calibrated to WeGlide data)
- Wind model with shear/turbulence
- Triangle task with waypoints
"""

import math
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .glider_dynamics import GliderDynamics, GliderState
from .task import TriangleTask
from .thermal_model import ThermalField
from .wind_model import WindModel

WIND_ERR_STD, WIND_ERR_TAU = 1.0, 300.0


class SoaringEnv(gym.Env):
    """
    Cross-country soaring environment.

    Observation space (13D):
        [x, y, alt, vx, vy, vz, roll_rate, yaw_rate, heading, groundspeed, dist_to_wp, bearing_to_wp, thermal_lift]

    Action space (2D continuous):
        [bank_cmd, pitch_cmd] in [-1, 1] range
        - bank_cmd: Commanded bank angle (scaled to ±60°)
        - pitch_cmd: Target airspeed, best glide + 10 m/s x pitch_cmd (positive = faster)

    Note on IL/RL semantics:
        - pitch_cmd in RL uses the same speed-control scale as IL action_pitch
        - dist_to_wp in RL targets the current task waypoint; IL uses a lookahead waypoint
        - BC initialization transfers low-level control; PPO adapts navigation behavior

    Reward:
        Shaped reward encouraging:
        - Progress toward waypoints
        - Thermal exploitation (only when making progress)
        - Efficiency (speed-to-fly)
        - Safety (altitude margin)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 1}

    def __init__(
        self,
        task_distance_km: float = 50.0,
        thermal_density: float = 0.3,
        wind_speed: float = 5.0,
        dt: float = 1.0,
        max_time: float = 7200.0,  # 2 hours
        min_altitude: float = 150.0,
        start_altitude: float = 1000.0,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        reward_mode: str = "energy",
        energy_ld: float = 20.0,
        finish_bonus: float = 300.0,
        finish_time_bonus: float = 0.0,
        crash_penalty: float = 100.0,
        task_sampler=None,
        thermal_radius: Optional[float] = None,
        lift_sensor: str = 'exact',
        wind_sensor: str = 'exact',
        thermal_drift: bool = False,
        energy_wind: bool = False,
        shaping_gamma: Optional[float] = None,
        time_penalty: float = 0.01,
        phi_cap: Optional[float] = None,
        race_clock: float = 0.0,
        reserve_margin: float = 150.0,
        reserve_cost: float = 0.0,
        sky_profile: str = "reference",
        altimeter_bias_m: float = 0.0,
        altimeter_bias_range_m: float = 0.0,
        energy_exchange: bool = False,
    ):
        """
        Initialize soaring environment.

        Args:
            task_distance_km: Triangle leg distance (km)
            thermal_density: Thermals per km²
            wind_speed: Mean wind speed (m/s)
            dt: Simulation timestep (seconds)
            max_time: Maximum episode time (seconds)
            min_altitude: Minimum safe altitude (meters)
            start_altitude: Initial altitude (meters)
            render_mode: Rendering mode
            seed: Random seed
            reward_mode: "energy" (default) uses potential-based shaping on
                glide-range surplus, so climbing in lift is rewarded. "legacy"
                is the original hand-tuned reward, kept for comparison; it
                penalizes circling in lift and its optimum is a straight glide.
            energy_ld: Glide ratio used to convert altitude into distance credit
                in the energy reward (below the polar's best L/D on purpose,
                to leave margin for wind and sink).
        """
        super().__init__()
        if reward_mode not in ("energy", "legacy"):
            raise ValueError(f"Unknown reward_mode: {reward_mode}")
        if sky_profile not in ("reference", "mixed", "changing", "shifted", "streets", "polar", "sonde_train", "sonde_mix", "sonde_log_mix", "sonde_dev", "sonde_log_dev", "sonde_test", "sonde_log_test"):
            raise ValueError(f"unknown sky profile {sky_profile}")
        self.sky_profile = sky_profile
        self.force_energy_exchange = energy_exchange
        if not math.isfinite(altimeter_bias_m):
            raise ValueError("altimeter bias must be finite")
        self.altimeter_bias_m = float(altimeter_bias_m)
        if not math.isfinite(altimeter_bias_range_m) or altimeter_bias_range_m < 0:
            raise ValueError("altimeter error range must be finite and nonnegative")
        self.altimeter_bias_range_m = float(altimeter_bias_range_m)
        self._episode_altimeter_offset = 0.0
        self.changing_sky = False
        self.reward_mode = reward_mode
        self.energy_ld = energy_ld
        # energy_wind: the potential counts the distance to go in still-air metres, each remaining leg
        # scaled by best-glide airspeed / ground speed along it in the mean wind at 1000 m. An upwind
        # leg then costs more height than a downwind one, as it does for a real pilot.
        self.energy_wind = energy_wind
        # shaping_gamma: None keeps the original shaping, 10 (Phi' - Phi) per step. Set it to the PPO
        # discount for exact potential-based shaping (Ng et al. 1999): 10 (gamma Phi' - Phi), with
        # Phi = 0 at a finish, landout or deadline. The shaping then sums to a constant
        # over any episode, so the return differs from the task reward (finish, turnpoints, landing out,
        # time) only by -10 Phi(start): nothing is paid for loitering high, or for finishing high.
        # The original form adds 10 (1 - gamma) Phi' each step, a standing reward for a high glide surplus.
        self.shaping_gamma = shaping_gamma
        self.time_penalty = time_penalty   # energy reward: cost per second aloft
        # phi_cap (km): the potential never exceeds this, i.e. height beyond what is needed to glide
        # home (plus phi_cap km of margin) is worth nothing. The per-step reward 10 (Phi' - Phi) contains
        # a standing term 10 (1 - gamma) Phi', which paid fine-tuned agents to loiter high near the goal
        # instead of finishing; with the cap that term is at most 10 (1 - gamma) phi_cap.
        self.phi_cap = phi_cap
        if reward_mode != "energy" and (race_clock or reserve_cost):
            raise ValueError("race and reserve costs require the energy reward")
        if not all(math.isfinite(v) for v in (race_clock, reserve_margin, reserve_cost)):
            raise ValueError("race and reserve settings must be finite")
        if race_clock < 0 or reserve_cost < 0 or reserve_margin <= 0:
            raise ValueError("race costs must be nonnegative and the reserve margin positive")
        self.race_clock, self.reserve_margin, self.reserve_cost = race_clock, reserve_margin, reserve_cost
        # Energy-mode sparse terms. Completion dominates; no reward for finishing fast, so
        # time spent climbing in lift costs only the small per-step time penalty.
        self.finish_bonus = finish_bonus
        self.finish_time_bonus = finish_time_bonus
        self.crash_penalty = crash_penalty
        # Optional callable rng -> dict(turnpoints, thermal_density, wind_speed, max_time), see task_generator.py
        self.task_sampler = task_sampler
        # thermal_radius: median thermal radius (m), None = WeGlide default 450.
        # lift_sensor: what the pilot's lift reading (sensed_lift) is: 'exact' thermal lift at the
        # glider, 'vario' (2 s lag + 0.15 m/s noise, like a netto vario) or 'off'. A task sampler
        # may set either per task.
        self.thermal_radius, self.lift_sensor = thermal_radius, lift_sensor
        self._radius_kw, self._sensor_kw = thermal_radius, lift_sensor
        # wind_sensor: what sensed_wind() returns: 'exact' mean wind, or 'estimate' = mean wind plus
        # a slowly wandering error (1 m/s std per axis, 5 min correlation), like a pilot's drift estimate.
        self.wind_sensor, self._wind_sensor_kw = wind_sensor, wind_sensor
        self._wind_err = np.zeros(2)
        # thermal_drift: the thermal field (and its clouds) moves with the air mass the glider is in:
        # each step it shifts by the mean wind at the glider's height, so a glider circling in a
        # thermal drifts with it, as in a real (leaning) thermal. The field wraps round its bounds
        # so it never runs out upwind.
        self.thermal_drift, self._drift_kw = thermal_drift, thermal_drift
        self._drift_off = np.zeros(2)
        self.sensed_lift, self._vario = 0.0, 0.0
        self.cues = None
        self.task_meta: Dict[str, Any] = {}
        self._prev_potential = 0.0
        self._prev_height = 0.0
        self._reward_terms: Dict[str, float] = {}

        self.task_distance_km = task_distance_km
        self.thermal_density = thermal_density
        self.wind_speed = wind_speed
        self.dt = dt
        self.max_time = max_time
        self.min_altitude = min_altitude
        self.start_altitude = start_altitude
        self.render_mode = render_mode

        # Initialize RNG
        self._np_random = np.random.default_rng(seed)

        # Observation space: 13D state (added thermal_lift for explicit thermal sensing)
        self.observation_space = spaces.Box(
            low=np.array([
                -200000, -200000, 0,  # x, y, alt
                -100, -100, -50,  # vx, vy, vz
                -1.0, -1.0,  # roll_rate, yaw_rate
                -np.pi, 0,  # heading, groundspeed
                0, -np.pi,  # dist_to_wp, bearing_to_wp
                -2.0,  # thermal_lift (negative = sink)
            ], dtype=np.float32),
            high=np.array([
                200000, 200000, 5000,  # x, y, alt
                100, 100, 50,  # vx, vy, vz
                1.0, 1.0,  # roll_rate, yaw_rate
                np.pi, 100,  # heading, groundspeed
                200000, np.pi,  # dist_to_wp, bearing_to_wp
                5.0,  # thermal_lift (max ~5 m/s)
            ], dtype=np.float32),
            dtype=np.float32,
        )

        # Action space: 2D continuous [-1, 1]
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Initialize components (will be reset in reset())
        self.glider = GliderDynamics(dt=dt)
        self.state: Optional[GliderState] = None
        self.task: Optional[TriangleTask] = None
        self.thermals: Optional[ThermalField] = None
        self.wind: Optional[WindModel] = None

        # Episode tracking
        self.time = 0.0
        self.episode_reward = 0.0
        self.step_count = 0

        # Metrics
        self._prev_dist_to_wp = 0.0
        self._prev_remaining_distance = 0.0
        self._total_climb = 0.0
        self._time_in_thermal = 0.0
        self._current_thermal_lift = 0.0  # Current thermal lift for observation

        # Cached nav info for performance (computed once per step)
        self._cached_nav_info: Optional[Dict[str, Any]] = None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset environment for new episode.

        Args:
            seed: Random seed
            options: Additional options (e.g., task_distance, thermal_density)

        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)

        if seed is not None:
            self._np_random = np.random.default_rng(seed)

        # Apply options
        if options:
            if 'task_distance_km' in options:
                self.task_distance_km = options['task_distance_km']
            if 'thermal_density' in options:
                self.thermal_density = options['thermal_density']
            if 'wind_speed' in options:
                self.wind_speed = options['wind_speed']

        # Create task
        if self.task_sampler is not None:
            from .task_generator import build_task
            cfg = self.task_sampler(self._np_random)
            self.task = build_task(cfg['turnpoints'])
            self.thermal_density, self.wind_speed, self.max_time = cfg['thermal_density'], cfg['wind_speed'], cfg['max_time']
            self.thermal_radius = cfg.get('thermal_radius', self._radius_kw)
            self.lift_sensor = cfg.get('lift_sensor', self._sensor_kw)
            self.wind_sensor = cfg.get('wind_sensor', self._wind_sensor_kw)
            self.thermal_drift = cfg.get('thermal_drift', self._drift_kw)
            self.task_meta = {k: v for k, v in cfg.items() if k != 'turnpoints'}
            self.task_meta['total_km'] = self.task.total_distance / 1000.0
        else:
            self.task_meta = {}
            self.task = TriangleTask.create_triangle(
                center_x=0.0,
                center_y=0.0,
                leg_distance_km=self.task_distance_km,
                rotation=self._np_random.uniform(0, 2 * np.pi),
            )

        # Create thermal field
        bounds = self.task.get_bounds(margin=10000)
        th_seed = int(self._np_random.integers(0, 2**31))
        if self.altimeter_bias_range_m:
            baro_rng = np.random.default_rng([th_seed, 83177])
            self._episode_altimeter_offset = baro_rng.uniform(-self.altimeter_bias_range_m, self.altimeter_bias_range_m)
        else:
            self._episode_altimeter_offset = 0.0
        self._weather_rng = np.random.default_rng([th_seed, 2301])
        sounding = self.sky_profile.startswith("sonde_") and (self.sky_profile not in ("sonde_mix","sonde_log_mix") or
                    np.random.default_rng([th_seed,4863]).random()<.50)
        self.changing_sky = sounding or self.sky_profile in ("changing","shifted","streets","polar") or (
            self.sky_profile in ("mixed","sonde_mix","sonde_log_mix") and self._weather_rng.random()<.65)
        self.glider.energy_exchange = self.changing_sky or self.force_energy_exchange
        self.glider.CD0, self.glider.K = GliderDynamics.CD0, GliderDynamics.K
        if self.sky_profile=="polar":self.glider.use_headline_polar()
        self.glider.MASS = GliderDynamics.MASS
        field_cls=ThermalField
        if self.sky_profile=='streets':
            from .street_field import StreetField
            field_cls=StreetField
        self.thermals = field_cls(
            bounds=bounds,
            density=self.thermal_density,
            seed=th_seed,
            radius_mean=self.thermal_radius,
        )
        # Cloud cues and vario noise use their own stream, so they never change the task, thermals or wind
        from .clouds import make_cues
        self._sensor_rng = np.random.default_rng([th_seed, 7])
        launch_alt = self.start_altitude
        if self.changing_sky:
            shifted = self.sky_profile in ('shifted','streets','polar')
            wr = self._weather_rng
            launch_alt = float(wr.uniform(650 if shifted else 750, 1250))
            self.glider.MASS *= float(wr.uniform(.90,1.10))
            self._drift_height = wr.uniform(650,1250)
            self._climb_lag = wr.uniform(2.5,5.0) if shifted else wr.uniform(1.5,3.5)
            self._gross_vario = self._sensed_gross = 0.0
            self._baro = self._sensed_alt = launch_alt
            self._mean_strength = self.thermals._thermal_strength.copy()
            count = len(self._mean_strength)
            self._phase = wr.uniform(0, 2*math.pi, count)
            self._frequency = 2*math.pi/wr.uniform(360 if shifted else 600, 1260 if shifted else 1800, count)
            cue_options=dict(p_detect=wr.uniform(.40,.65) if shifted else wr.uniform(.55,.85),
                             jitter=wr.uniform(350,650), false_frac=wr.uniform(.18,.46))
            self.cues = make_cues(self.thermals,self._sensor_rng,**cue_options)
            self._age_thermals(0.)
        else:
            self.cues = make_cues(self.thermals, self._sensor_rng)
        self._wind_err = self._sensor_rng.normal(0.0, WIND_ERR_STD, 2) if self.wind_sensor == 'estimate' else np.zeros(2)

        # Create wind model
        self.wind = WindModel(
            mean_speed=self.wind_speed,
            mean_direction=self._np_random.uniform(0, 2 * np.pi),
            turbulence_intensity=0.1,
            seed=int(self._np_random.integers(0, 2**31)),
        )

        if sounding:
            from .observed_wind import apply_sounding
            day=apply_sounding(self.wind,self.sky_profile,seed,th_seed)
            self.task_meta.update(sounding_day=day, wind_speed=self.wind.mean_speed,
                                  wind_speed_1000m=math.hypot(*self.wind.get_wind_at_altitude(1000.)))
        if self.sky_profile=='streets':
            # An independent weather stream leaves the task, launch, wind and
            # instrument errors unchanged relative to the paired shifted case.
            streets_rng=np.random.default_rng([th_seed,613])
            self.thermals.organize(self.wind.mean_direction,streets_rng)
            self.cues=make_cues(self.thermals,np.random.default_rng([th_seed,7]),
                                reference_strengths=self._mean_strength,**cue_options)
        self._drift_off = np.zeros(2)

        drill = self.task_meta.get('recovery_launch', False)
        if drill:
            launch_alt = self._weather_rng.uniform(525.,875.)
            if self.changing_sky:
                self._baro = self._sensed_alt = launch_alt
        # Initialize glider state at start waypoint
        start_wp = self.task.waypoints[0]
        initial_heading = self._np_random.uniform(0, 2 * np.pi)

        wind_x, wind_y = self.wind.get_wind_at_altitude(launch_alt)
        self.state = GliderState(
            x=start_wp.x + self._np_random.uniform(-500, 500),
            y=start_wp.y + self._np_random.uniform(-500, 500),
            alt=launch_alt,
            vx=25.0 * np.sin(initial_heading) + wind_x,
            vy=25.0 * np.cos(initial_heading) + wind_y,
            wind_x=wind_x, wind_y=wind_y,
            vz=0.0,
            bank=0.0,
            pitch=0.0,
            heading=initial_heading,
        )

        if drill:
            # Training-only reset distribution. The pilot still has to navigate
            # every cylinder and never receives the thermal centre or the reset tag.
            x, y = self.thermals._thermal_x, self.thermals._thermal_y
            nearby = np.flatnonzero((x-start_wp.x)**2+(y-start_wp.y)**2 < 1300.**2)
            if len(nearby):
                k = self._weather_rng.choice(nearby)
                az = self._weather_rng.uniform(0.,2.*math.pi)
                r = self.thermals._thermal_radius[k]*self._weather_rng.uniform(.65,1.6)
                self.state.x = x[k]+r*math.sin(az)
                self.state.y = y[k]+r*math.cos(az)
        # Reset tracking
        self.time = 0.0
        self.episode_reward = 0.0
        self.step_count = 0
        self._total_climb = 0.0
        self._time_in_thermal = 0.0
        self._current_thermal_lift = 0.0
        self.sensed_lift, self._vario = 0.0, 0.0
        self._cached_nav_info = None  # Clear stale cache from previous episode

        # Get initial distance to waypoint
        nav_info = self.task.get_nav_info(self.state.x, self.state.y)
        self._prev_dist_to_wp = nav_info['dist_to_wp']
        self._prev_remaining_distance = self.task.remaining_distance
        self._prev_potential = self._potential(self.task.distance_to_go(self.state.x, self.state.y))
        self._prev_height = max(self.state.alt - self.min_altitude, 0.0)
        self._reward_terms = {}

        obs = self._get_observation()
        info = self._get_info()

        return obs, info

    @property
    def pilot_altitude(self):
        indicated = self._sensed_alt if self.changing_sky else self.state.alt
        return indicated + self.altimeter_bias_m + self._episode_altimeter_offset

    @property
    def pilot_climb(self):
        return self._sensed_gross if self.changing_sky else self.state.vz

    def _age_thermals(self, time):
        # A renewing footprint, with independent phase and period per thermal.
        # Strength varies around the original mean. The cloud is an imperfect
        # cue to the footprint, not a measurement of instantaneous field lift.
        self.thermals._thermal_strength[:] = self._mean_strength * (
            1.0 + .75 * np.sin(self._phase + self._frequency*time))

    def field_xy(self, x: float, y: float) -> Tuple[float, float]:
        """Ground position -> position in the (possibly drifting, wrapped) thermal field's own frame."""
        if not self.thermal_drift:
            return x, y
        x0, y0, x1, y1 = self.thermals.bounds
        fx = x - self._drift_off[0]
        fy = y - self._drift_off[1]
        return x0 + (fx - x0) % (x1 - x0), y0 + (fy - y0) % (y1 - y0)

    def sensed_wind(self, alt: float) -> Tuple[float, float]:
        """Wind at this height as the pilot knows it (exact, or with the estimate's error)."""
        wx, wy = self.wind.get_wind_at_altitude(max(alt, 1.0))
        return wx + self._wind_err[0], wy + self._wind_err[1]

    def step(
        self,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one environment step.

        Args:
            action: [bank_cmd, pitch_cmd] in [-1, 1]

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        assert self.state is not None, "Must call reset() before step()"

        # Clip action to valid range
        action = np.clip(action, -1.0, 1.0)
        bank_cmd, pitch_cmd = action

        # Get wind at current position
        wind_x, wind_y, wind_z = self.wind.get_wind(
            self.state.x, self.state.y, self.state.alt,
            airspeed=self.state.airspeed,
            dt=self.dt,
        )

        # Get thermal lift at current position
        if self.changing_sky and self.step_count % 5 == 0:
            self._age_thermals(self.time)
            if self.sky_profile=='streets':self.thermals.refresh_sink()
        fx, fy = self.field_xy(self.state.x, self.state.y)
        thermal_lift = self.thermals.get_lift(fx, fy, self.state.alt)
        self._current_thermal_lift = thermal_lift  # Store for observation
        if self.lift_sensor == 'exact':
            self.sensed_lift = thermal_lift
        elif self.lift_sensor == 'vario':
            netto = thermal_lift + wind_z if self.changing_sky else thermal_lift
            tau = self._climb_lag if self.changing_sky else 2.0
            self._vario += (netto - self._vario) * self.dt / (tau + self.dt)
            self.sensed_lift = self._vario + float(self._sensor_rng.normal(0.0, 0.15))
        elif self.lift_sensor == 'off':
            self.sensed_lift = 0.0
        else:
            raise ValueError(f'lift_sensor {self.lift_sensor!r}')
        if self.thermal_drift:
            drift_alt = self._drift_height if self.changing_sky else max(self.state.alt, 1.0)
            mwx, mwy = self.wind.get_wind_at_altitude(drift_alt)
            self._drift_off += (mwx * self.dt, mwy * self.dt)
        if self.wind_sensor == 'estimate':   # AR(1) error, stationary std WIND_ERR_STD
            a = np.exp(-self.dt / WIND_ERR_TAU)
            self._wind_err = a * self._wind_err + np.sqrt(1 - a * a) * WIND_ERR_STD * self._sensor_rng.normal(0.0, 1.0, 2)

        # Track thermal time
        if thermal_lift > 0.5:
            self._time_in_thermal += self.dt

        # Step glider dynamics (wind_z contains vertical turbulence)
        if self.changing_sky:
            air_before = math.hypot(self.state.vx-wind_x,self.state.vy-wind_y)
        self.state = self.glider.step(
            self.state,
            bank_cmd=bank_cmd,
            pitch_cmd=pitch_cmd,
            wind_x=wind_x,
            wind_y=wind_y,
            wind_z=wind_z,
            thermal_lift=thermal_lift,
        )

        if self.changing_sky:
            kinetic_rate = (self.state.airspeed**2 - air_before**2)/(2*self.glider.G*self.dt)
            gross = self.state.vz + kinetic_rate
            self._gross_vario += (gross-self._gross_vario)*self.dt/(self._climb_lag+self.dt)
            self._sensed_gross = self._gross_vario + self._sensor_rng.normal(0.,.16)
            self._baro += (self.state.alt-self._baro)*self.dt/(1.+self.dt)
            self._sensed_alt = self._baro + self._sensor_rng.normal(0.,1.5)
        # Track climb
        if self.state.vz > 0:
            self._total_climb += self.state.vz * self.dt

        self.time += self.dt
        self.step_count += 1
        crashed = self.state.alt < self.min_altitude
        # Crossing the floor invalidates a simultaneous waypoint or finish.
        wp_reached, task_finished, progress = False, False, 0.0
        if not crashed and self.time <= self.max_time:
            wp_reached, task_finished, progress = self.task.update(
                self.state.x, self.state.y, self.state.alt, self.time
            )

        self._cached_nav_info = self.task.get_nav_info(self.state.x, self.state.y)
        outcome = None
        if crashed:
            outcome = 'landed_out'
        elif task_finished:
            outcome = 'finished'
        elif self.time >= self.max_time:
            outcome = 'timeout'
        terminated = outcome is not None

        if self.reward_mode == "energy":
            reward = self._compute_energy_reward(wp_reached, task_finished, crashed, terminated)
        else:
            # Legacy reward (uses cached nav_info)
            reward = self._compute_reward(
                thermal_lift=thermal_lift,
                wp_reached=wp_reached,
                task_finished=task_finished,
                progress=progress,
            )
            if crashed:
                reward -= 100.0  # Crash penalty
            if task_finished:
                reward += 500.0  # Completion bonus
        self.episode_reward += reward

        # Update previous distance for next step (use cached values)
        self._prev_dist_to_wp = self._cached_nav_info['dist_to_wp']
        self._prev_remaining_distance = self._cached_nav_info.get('remaining_distance', 0.0)

        obs = self._get_observation()
        info = self._get_info()

        info['outcome'] = outcome
        return obs, reward, terminated, False, info

    def _get_observation(self) -> np.ndarray:
        """Get current observation (uses cached nav_info)."""
        # Use cached nav_info if available, otherwise compute
        if self._cached_nav_info is not None:
            nav_info = self._cached_nav_info
        elif self.task:
            nav_info = self.task.get_nav_info(self.state.x, self.state.y)
        else:
            nav_info = {'dist_to_wp': 0.0, 'bearing_to_wp': 0.0}

        heading = ((self.state.heading + np.pi) % (2 * np.pi)) - np.pi

        obs = np.array([
            self.state.x,
            self.state.y,
            self.state.alt,
            self.state.vx,
            self.state.vy,
            self.state.vz,
            self.state.roll_rate,
            self.state.yaw_rate,
            heading,
            self.state.groundspeed,
            nav_info['dist_to_wp'],
            nav_info['bearing_to_wp'],
            self._current_thermal_lift,  # Explicit thermal sensing
        ], dtype=np.float32)

        return obs

    def _potential(self, remaining_distance: float) -> float:
        """Glide-range surplus in km: distance reachable on current height minus distance left."""
        height = max(self.state.alt - self.min_altitude, 0.0)
        if self.changing_sky:
            height += (self.state.airspeed**2-self.glider.V_BEST_LD**2)/(2*self.glider.G)
        if self.energy_wind:
            remaining_distance = self._air_distance_to_go()
        phi = (height * self.energy_ld - remaining_distance) / 1000.0
        return phi if self.phi_cap is None else min(phi, self.phi_cap)

    def _air_distance_to_go(self) -> float:
        """distance_to_go in still-air metres: each remaining leg x V / ground speed in the mean wind."""
        t = self.task
        if t.finished or t.current_waypoint is None:
            return 0.0
        wx, wy = self.wind.get_wind_at_altitude(1000.0)
        v = float(self.glider.V_BEST_LD)
        pts = [(self.state.x, self.state.y)] + [(w.x, w.y) for w in t.waypoints[t.current_waypoint_idx:]]
        total = 0.0
        for i in range(len(pts) - 1):
            dx, dy = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
            d = math.hypot(dx, dy)
            if i == 0:
                seg = max(d - t.current_waypoint.radius, 0.0)
            else:
                seg = d
            if d < 1e-6:
                continue
            ux, uy = dx / d, dy / d
            along = wx * ux + wy * uy
            cross = abs(-wx * uy + wy * ux)
            g = math.sqrt(max(v * v - cross * cross, 1.0)) + along
            total += seg * v / max(g, 3.0)
        return total

    def _compute_energy_reward(self, wp_reached: bool, task_finished: bool, crashed: bool, terminated: bool) -> float:
        """
        Potential-based shaping (Ng et al. 1999) on glide-range surplus, plus sparse terms.

        Closing distance and gaining height both raise the potential, so a pilot is paid
        for climbing in lift and for gliding efficiently, and loses when circling in sink.
        """
        remaining = self.task.distance_to_go(self.state.x, self.state.y)
        height = max(self.state.alt - self.min_altitude, 0.0)
        potential = self._potential(remaining)
        # Split the potential change into its distance and height parts for logging
        d_height = 10.0 * (height - self._prev_height) * self.energy_ld / 1000.0
        d_dist = 10.0 * (potential - self._prev_potential) - d_height
        if self.shaping_gamma is not None:
            g = self.shaping_gamma
            nxt = 0.0 if terminated else potential
            shaped = 10.0 * (g * nxt - self._prev_potential)
            next_height = 0.0 if terminated else height
            d_height = 10.0 * (g * next_height - self._prev_height) * self.energy_ld / 1000.0
            d_dist = shaped - d_height
        self._prev_potential = potential
        self._prev_height = height
        bonus = 0.0
        if wp_reached and not task_finished:
            bonus += 10.0
        if task_finished:
            bonus += self.finish_bonus + self.finish_time_bonus * max(0.0, 1.0 - self.time / self.max_time)
        if crashed:
            bonus -= self.crash_penalty
        terms = {'distance': d_dist, 'height': d_height, 'time': -self.time_penalty * self.dt, 'bonus': bonus}
        if self.race_clock:
            # Integrates to elapsed fraction on success and a full budget on failure.
            # Charge the unused time on a landout so ending a flight early earns no time saving.
            elapsed = min(self.dt, max(0.0, self.max_time - (self.time - self.dt)))
            if crashed:
                elapsed += max(0.0, self.max_time - self.time)
            terms['race_clock'] = -self.race_clock * elapsed / self.max_time
        if self.reserve_cost:
            deficit = max(0.0, 1.0 - height / self.reserve_margin)
            terms['reserve'] = -self.reserve_cost * deficit**2 * self.dt
        for k, v in terms.items():
            self._reward_terms[k] = self._reward_terms.get(k, 0.0) + v
        return float(sum(terms.values()))

    def _compute_reward(
        self,
        thermal_lift: float,
        wp_reached: bool,
        task_finished: bool,
        progress: float,
    ) -> float:
        """
        Compute shaped reward.

        Components:
        - Distance progress toward waypoint
        - Thermal exploitation
        - Speed efficiency
        - Altitude safety margin
        """
        reward = 0.0

        # 1. Distance progress (primary shaping) - uses cached nav_info
        nav_info = self._cached_nav_info if self._cached_nav_info else self.task.get_nav_info(self.state.x, self.state.y)
        dist_to_wp = nav_info['dist_to_wp']
        remaining_distance = nav_info.get('remaining_distance', 0.0)

        if self.task.started and not self.task.finished:
            # Reward for getting closer to waypoint
            dist_delta = self._prev_dist_to_wp - dist_to_wp
            if wp_reached:
                dist_delta = 0.0
            progress_reward = np.clip(dist_delta / 50.0, -2.0, 2.0)
            reward += 1.5 * progress_reward

            # Penalize moving away from the waypoint
            if dist_delta < -5.0:
                reward -= 0.3

            # Time penalty to discourage loitering
            reward -= 0.02

            # Penalize loitering in lift without making progress
            if thermal_lift > 0.5 and dist_delta < 2.0:
                # In lift but not advancing toward goal
                # Scale penalty to exceed thermal reward (~0.45 max)
                loiter_penalty = 0.5 * (1.0 - dist_delta / 2.0)
                reward -= max(0, loiter_penalty)
            elif thermal_lift < 0.5 and abs(dist_delta) < 1.0:
                # Not in thermal and not moving
                reward -= 0.03

            # Reward overall progress toward task completion
            remaining_delta = self._prev_remaining_distance - remaining_distance
            remaining_reward = np.clip(remaining_delta / 200.0, -2.0, 2.0)
            reward += 0.4 * remaining_reward

            # Encourage heading alignment toward the waypoint
            angle_diff = ((nav_info['bearing_to_wp'] - self.state.heading + np.pi) % (2 * np.pi)) - np.pi
            reward += 0.08 * np.cos(angle_diff)

        # Waypoint reached bonus
        if wp_reached:
            reward += 50.0

        # 2. Thermal exploitation
        if thermal_lift > 0.5:
            # Reward for being in lift
            climb_reward = min(thermal_lift / 2.0, 1.0)  # Cap at 2 m/s
            reward += 0.4 * climb_reward  # Increased from 0.2 to encourage thermaling

            # Bonus for centered thermaling (banking while in lift)
            if abs(self.state.bank) > 0.3:  # ~17 degrees
                reward += 0.05

        # 3. Efficiency and loitering penalty
        # Reward for flying at appropriate speed
        groundspeed = self.state.groundspeed
        if self.task.started:
            # Higher speeds are better when not thermaling
            if thermal_lift < 0.5:
                speed_factor = min(groundspeed / 30.0, 1.5)  # Optimal around 30 m/s
                reward += 0.05 * speed_factor  # Increased from 0.01
                if groundspeed < 18.0:
                    reward -= 0.02
            else:
                # Slow down in thermals
                if groundspeed < 25.0:
                    reward += 0.05

        # 4. Safety - altitude margin
        alt_margin = (self.state.alt - self.min_altitude) / 1000.0
        if alt_margin < 0.5:
            # Penalty for getting too low
            reward -= 0.1 * (0.5 - alt_margin)
        elif alt_margin > 1.0:
            # Small bonus for good altitude
            reward += 0.02

        return reward

    def _get_info(self) -> Dict[str, Any]:
        """Get info dictionary (uses cached nav_info)."""
        nav_info = self._cached_nav_info if self._cached_nav_info else self.task.get_nav_info(self.state.x, self.state.y)
        thermal_stats = self.thermals.get_statistics()
        wind_info = self.wind.get_info()

        return {
            'time': self.time,
            'altitude': self.state.alt,
            'groundspeed': self.state.groundspeed,
            'airspeed': self.state.airspeed,
            'climb_rate': self.state.vz,
            'bank_angle': np.degrees(self.state.bank),
            'heading': np.degrees(self.state.heading),
            'position': (self.state.x, self.state.y),
            'task_started': self.task.started,
            'task_finished': self.task.finished,
            'current_waypoint': nav_info.get('wp_name', 'Unknown'),
            'dist_to_waypoint': nav_info['dist_to_wp'],
            'remaining_distance': nav_info.get('remaining_distance', 0),
            'distance_to_go': self.task.distance_to_go(self.state.x, self.state.y),
            'task_distance': self.task.total_distance,
            'reward_terms': dict(self._reward_terms),
            'total_climb': self._total_climb,
            'time_in_thermal': self._time_in_thermal,
            'episode_reward': self.episode_reward,
            'n_thermals': thermal_stats.get('n_thermals', 0),
            'wind_speed': wind_info['mean_speed'],
            'wind_direction': wind_info['mean_direction_deg'],
        }

    def render(self):
        """Render environment (placeholder)."""
        if self.render_mode == "human":
            info = self._get_info()
            print(
                f"T={info['time']:.0f}s | "
                f"Alt={info['altitude']:.0f}m | "
                f"GS={info['groundspeed']:.1f}m/s | "
                f"Climb={info['climb_rate']:.1f}m/s | "
                f"Bank={info['bank_angle']:.0f}° | "
                f"WP={info['current_waypoint']} ({info['dist_to_waypoint']:.0f}m)"
            )
        return None

    def close(self):
        """Clean up resources."""
        pass

    def set_task_config(
        self,
        task_distance_km: Optional[float] = None,
        thermal_density: Optional[float] = None,
        wind_speed: Optional[float] = None,
        max_time: Optional[float] = None,
    ) -> None:
        """
        Update task configuration for the next reset.

        This is used by curriculum callbacks to adjust difficulty.
        """
        if task_distance_km is not None:
            self.task_distance_km = float(task_distance_km)
        if thermal_density is not None:
            self.thermal_density = float(thermal_density)
        if wind_speed is not None:
            self.wind_speed = float(wind_speed)
        if max_time is not None:
            self.max_time = float(max_time)

    def set_reward_mode(self, reward_mode: str) -> None:
        if reward_mode not in ("energy", "legacy"):
            raise ValueError(f"Unknown reward_mode: {reward_mode}")
        self.reward_mode = reward_mode


# Curriculum learning wrapper
class CurriculumSoaringEnv(SoaringEnv):
    """
    Soaring environment with curriculum learning support.

    Difficulty levels:
    - Easy: High thermal density, short task, low wind
    - Medium: Moderate conditions
    - Hard: Sparse thermals, long task, strong wind
    - Expert: Realistic challenging conditions
    """

    CURRICULUM_LEVELS = {
        'easy': {
            'task_distance_km': 15.0,
            'thermal_density': 0.5,  # Reduced from 0.7 for more realistic training
            'wind_speed': 0.5,
        },
        'medium': {
            'task_distance_km': 30.0,
            'thermal_density': 0.5,
            'wind_speed': 2.0,
        },
        'hard': {
            'task_distance_km': 60.0,
            'thermal_density': 0.35,
            'wind_speed': 5.0,
        },
        'expert': {
            'task_distance_km': 100.0,
            'thermal_density': 0.25,
            'wind_speed': 9.0,
        },
    }

    def __init__(self, level: str = 'easy', **kwargs):
        """
        Initialize curriculum environment.

        Args:
            level: Difficulty level ('easy', 'medium', 'hard', 'expert')
            **kwargs: Additional environment arguments
        """
        level_config = self.CURRICULUM_LEVELS.get(level, self.CURRICULUM_LEVELS['easy'])
        merged_kwargs = {**level_config, **kwargs}
        super().__init__(**merged_kwargs)
        self.level = level

    def set_level(self, level: str):
        """Change difficulty level."""
        if level in self.CURRICULUM_LEVELS:
            config = self.CURRICULUM_LEVELS[level]
            self.task_distance_km = config['task_distance_km']
            self.thermal_density = config['thermal_density']
            self.wind_speed = config['wind_speed']
            self.level = level
