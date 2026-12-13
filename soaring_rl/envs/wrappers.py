"""
Environment wrappers for observation normalization.
"""


import gymnasium as gym
import numpy as np

from ..data.preprocessing import StateNormalizer


class NormalizedObservationWrapper(gym.ObservationWrapper):
    """
    Apply a fixed StateNormalizer to observations.

    Ensures RL sees the same normalized feature scale as IL.
    Handles dimension mismatch when new features are added (e.g., thermal_lift).
    """

    def __init__(self, env: gym.Env, normalizer: StateNormalizer):
        super().__init__(env)
        self.normalizer = normalizer
        shape = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=shape,
            dtype=np.float32,
        )

        # Handle dimension mismatch (e.g., 12D normalizer with 13D observations)
        self._obs_dim = shape[0]
        self._norm_dim = len(normalizer.mean) if normalizer.mean is not None else self._obs_dim
        self._extended_mean = None
        self._extended_std = None

        if self._norm_dim < self._obs_dim and normalizer.mean is not None:
            # Extend normalizer stats for new features
            # New features get mean=0, std=1 (no normalization effect)
            extra_dims = self._obs_dim - self._norm_dim
            self._extended_mean = np.concatenate([
                normalizer.mean,
                np.zeros(extra_dims, dtype=np.float32)
            ])
            self._extended_std = np.concatenate([
                normalizer.std,
                np.ones(extra_dims, dtype=np.float32)
            ])
            print(f"  Extended normalizer from {self._norm_dim}D to {self._obs_dim}D")

    def observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float32)

        # Use extended stats if available
        if self._extended_mean is not None:
            if obs.ndim == 1:
                return ((obs - self._extended_mean) / self._extended_std).astype(np.float32)
            return ((obs - self._extended_mean) / self._extended_std).astype(np.float32)

        # Otherwise use original normalizer
        if obs.ndim == 1:
            return self.normalizer.transform(obs[None, :])[0].astype(np.float32)
        return self.normalizer.transform(obs).astype(np.float32)


def load_normalizer(path: str) -> StateNormalizer:
    """Load a StateNormalizer from a .npz file."""
    normalizer = StateNormalizer()
    normalizer.load(path)
    return normalizer


class EgocentricObservationWrapper(gym.ObservationWrapper):
    """
    Pilot-centred observation built from the simulator state.

    Replaces absolute map position and absolute heading/bearing (which the policy would
    have to difference, across a ±π wrap) with what a pilot actually uses: relative
    bearing to the turnpoint as sin/cos, distances, height above the floor, vario,
    sensed lift, airspeed, bank, turn rate and time left. All features are scaled to
    roughly [-1, 1] with fixed constants, so no fitted normalizer is needed.
    """

    N_FEATURES = 12

    def __init__(self, env: gym.Env, wind: bool = False, cloud_map: bool = False, wind_frame: str = 'heading'):
        super().__init__(env)
        # wind=True appends the wind at the glider's height in the glider's frame (along, across
        # the heading, /10 m/s), as a pilot would estimate it from drift. Off by default so
        # older models keep their 12 features.
        self.wind = wind
        # wind_frame: 'heading' gives the wind along / across the glider's heading, which swings by
        # twice the wind speed on every turn while circling; in strong wind those inputs leave the
        # training range and spoil centring. 'course' gives it along / across the line to the next
        # turnpoint (positive along = tailwind), which stays steady while circling. In straight flight
        # towards the turnpoint the two are the same, so a heading-frame policy can read either.
        if wind_frame not in ('heading', 'course'):
            raise ValueError(f'wind_frame {wind_frame!r}')
        self.wind_frame = wind_frame
        # cloud_map=True appends a coarse 7x7 map of cloud cues around the glider, in its own frame
        # (soaring_rl/envs/clouds.py): noisy positions and strengths, missing and false clouds.
        from .clouds import N_MAP
        self.cloud_map = cloud_map
        n = self.N_FEATURES + (2 if wind else 0) + (N_MAP if cloud_map else 0)
        self.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(n,), dtype=np.float32)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        e = self.env.unwrapped
        s, task = e.state, e.task
        nav = e._cached_nav_info or task.get_nav_info(s.x, s.y)
        rel = nav['bearing_to_wp'] - s.heading
        total = max(task.total_distance, 1.0)
        feats = np.array([
            np.sin(rel),
            np.cos(rel),
            min(nav['dist_to_wp'] / 10000.0, 10.0),
            task.distance_to_go(s.x, s.y) / total,
            (e.pilot_altitude - e.min_altitude) / 1000.0,
            e.pilot_climb / 3.0,
            e.sensed_lift / 3.0,
            s.airspeed / 30.0 - 1.0,
            s.bank / np.radians(60.0),
            s.yaw_rate / 0.3,
            1.0 - e.time / e.max_time,
            float(task.started),
        ], dtype=np.float32)
        if self.wind:
            wx, wy = e.sensed_wind(s.alt)
            ref = s.heading if self.wind_frame == 'heading' else nav['bearing_to_wp']
            sh, ch = np.sin(ref), np.cos(ref)
            feats = np.append(feats, np.array([(wx * sh + wy * ch) / 10.0, (wx * ch - wy * sh) / 10.0], np.float32))
        if self.cloud_map:
            from .clouds import cloud_map
            fx, fy = e.field_xy(s.x, s.y)
            feats = np.append(feats, cloud_map(e.cues, fx, fy, s.heading, e.thermals.bounds if e.thermal_drift else None))
        return feats
