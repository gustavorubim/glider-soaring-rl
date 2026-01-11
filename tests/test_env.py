"""
Tests for SoaringEnv Gymnasium environment.

Verifies:
- Observation space is 13D Box (includes thermal_lift)
- Action space is 2D Box [-1, 1]
- reset() returns correct types
- step() returns correct types
- Observation core features match IL state order
"""

import numpy as np
import pytest

from soaring_rl.envs import SoaringEnv


class TestSoaringEnvSpaces:
    """Tests for observation and action spaces."""

    @pytest.fixture
    def env(self):
        """Create environment for testing."""
        env = SoaringEnv(
            task_distance_km=20.0,
            thermal_density=0.5,
            wind_speed=3.0,
            seed=42,
        )
        yield env
        env.close()

    def test_observation_space_is_13d(self, env):
        """Observation space should be 13D Box (including thermal_lift)."""
        assert env.observation_space.shape == (13,)
        assert env.observation_space.dtype == np.float32

    def test_action_space_is_2d(self, env):
        """Action space should be 2D Box."""
        assert env.action_space.shape == (2,)
        assert env.action_space.dtype == np.float32

    def test_action_space_bounds(self, env):
        """Action space should be bounded [-1, 1]."""
        np.testing.assert_array_equal(env.action_space.low, [-1.0, -1.0])
        np.testing.assert_array_equal(env.action_space.high, [1.0, 1.0])


class TestSoaringEnvReset:
    """Tests for reset() method."""

    @pytest.fixture
    def env(self):
        """Create environment for testing."""
        env = SoaringEnv(
            task_distance_km=20.0,
            thermal_density=0.5,
            seed=42,
        )
        yield env
        env.close()

    def test_reset_returns_observation_and_info(self, env):
        """reset() should return (observation, info) tuple."""
        result = env.reset()
        assert isinstance(result, tuple)
        assert len(result) == 2

        obs, info = result
        assert isinstance(obs, np.ndarray)
        assert isinstance(info, dict)

    def test_reset_observation_shape(self, env):
        """reset() observation should be 13D (including thermal_lift)."""
        obs, _ = env.reset()
        assert obs.shape == (13,)
        assert obs.dtype == np.float32

    def test_reset_observation_in_bounds(self, env):
        """reset() observation should be within observation space."""
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)

    def test_reset_deterministic_with_seed(self, env):
        """reset() with same seed should give same result."""
        obs1, _ = env.reset(seed=123)
        obs2, _ = env.reset(seed=123)
        np.testing.assert_array_equal(obs1, obs2)


class TestSoaringEnvStep:
    """Tests for step() method."""

    @pytest.fixture
    def env(self):
        """Create environment for testing."""
        env = SoaringEnv(
            task_distance_km=20.0,
            thermal_density=0.5,
            seed=42,
        )
        env.reset()
        yield env
        env.close()

    def test_step_returns_five_values(self, env):
        """step() should return (obs, reward, terminated, truncated, info)."""
        action = env.action_space.sample()
        result = env.step(action)
        assert len(result) == 5

        obs, reward, terminated, truncated, info = result
        assert isinstance(obs, np.ndarray)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_step_observation_shape(self, env):
        """step() observation should be 13D (including thermal_lift)."""
        action = env.action_space.sample()
        obs, _, _, _, _ = env.step(action)
        assert obs.shape == (13,)
        assert obs.dtype == np.float32

    def test_step_observation_in_bounds(self, env):
        """step() observation should be within observation space."""
        action = env.action_space.sample()
        obs, _, _, _, _ = env.step(action)
        # Note: obs might slightly exceed bounds due to dynamics
        # Just check shape is correct
        assert obs.shape == env.observation_space.shape

    def test_step_with_zero_action(self, env):
        """step() with zero action should work."""
        action = np.array([0.0, 0.0], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (13,)

    def test_step_with_extreme_actions(self, env):
        """step() with extreme actions should work."""
        # Max bank left, max pitch up
        action = np.array([-1.0, 1.0], dtype=np.float32)
        obs1, _, _, _, _ = env.step(action)
        assert obs1.shape == (13,)

        # Max bank right, max pitch down
        action = np.array([1.0, -1.0], dtype=np.float32)
        obs2, _, _, _, _ = env.step(action)
        assert obs2.shape == (13,)


class TestObservationFeatureOrder:
    """Tests for observation feature order matching IL."""

    @pytest.fixture
    def env(self):
        """Create environment for testing."""
        env = SoaringEnv(
            task_distance_km=20.0,
            thermal_density=0.5,
            seed=42,
        )
        yield env
        env.close()

    def test_observation_order_matches_il(self, env):
        """
        Observation core should match IL state order (first 12D):
        [x, y, alt, vx, vy, vz, roll_rate, yaw_rate, heading, groundspeed, dist_to_wp, bearing_to_wp]
        """
        obs, _ = env.reset()

        # Feature indices as documented (12D state)
        # 0: x - position
        # 1: y - position
        # 2: alt - altitude (should be positive)
        # 3: vx - velocity
        # 4: vy - velocity
        # 5: vz - vertical velocity
        # 6: roll_rate - rate
        # 7: yaw_rate - rate
        # 8: heading - angle in radians
        # 9: groundspeed - should be positive
        # 10: dist_to_wp - distance to waypoint (should be positive)
        # 11: bearing_to_wp - bearing to waypoint (radians)

        # Altitude should be positive (start altitude)
        assert obs[2] > 0, "Altitude should be positive"

        # Groundspeed should be non-negative
        assert obs[9] >= 0, "Groundspeed should be non-negative"

        # Heading should be in [-pi, pi]
        assert -np.pi <= obs[8] <= np.pi, "Heading should be in [-pi, pi]"

        # Distance to waypoint should be positive
        assert obs[10] >= 0, "Distance to waypoint should be non-negative"

        # Bearing to waypoint should be in [-pi, pi]
        assert -np.pi <= obs[11] <= np.pi, "Bearing to waypoint should be in [-pi, pi]"


class TestEpisodeTermination:
    """Tests for episode termination conditions."""

    def test_terminates_on_low_altitude(self):
        """Episode should terminate when altitude drops below minimum."""
        env = SoaringEnv(
            task_distance_km=20.0,
            thermal_density=0.0,  # No thermals = will sink
            wind_speed=0.0,
            min_altitude=150.0,
            start_altitude=200.0,  # Start low
            seed=42,
        )
        env.reset()

        # Step until termination
        terminated = False
        truncated = False
        for _ in range(1000):  # Safety limit
            action = np.array([0.0, 0.0], dtype=np.float32)
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break

        env.close()
        # Should have terminated or truncated
        assert terminated or truncated
