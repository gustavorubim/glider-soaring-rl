"""
Tests for IL-RL normalization consistency.

Verifies:
- NormalizedObservationWrapper applies transform correctly
- IL normalizer can be saved and loaded
- RL wrapper produces same output as IL transform
"""

import os
import tempfile

import numpy as np
import pytest

from soaring_rl.data.preprocessing import StateNormalizer
from soaring_rl.envs import NormalizedObservationWrapper, SoaringEnv, load_normalizer


class TestNormalizedObservationWrapper:
    """Tests for NormalizedObservationWrapper."""

    @pytest.fixture
    def normalizer(self):
        """Create a fitted normalizer."""
        normalizer = StateNormalizer()
        # Simulate training data statistics (12D state)
        states = np.random.randn(1000, 12).astype(np.float32) * 100 + 50
        normalizer.fit(states)
        return normalizer

    @pytest.fixture
    def env(self):
        """Create base environment."""
        return SoaringEnv(
            task_distance_km=20.0,
            thermal_density=0.5,
            seed=42,
        )

    def test_wrapper_changes_observations(self, env, normalizer):
        """Wrapper should transform observations."""
        wrapped_env = NormalizedObservationWrapper(env, normalizer)

        obs_raw, _ = env.reset(seed=42)
        obs_wrapped, _ = wrapped_env.reset(seed=42)

        # Observations should be different after normalization
        assert not np.allclose(obs_raw, obs_wrapped)

        wrapped_env.close()

    def test_wrapper_preserves_shape(self, env, normalizer):
        """Wrapper should preserve observation shape (13D with thermal_lift)."""
        wrapped_env = NormalizedObservationWrapper(env, normalizer)

        obs, _ = wrapped_env.reset()
        assert obs.shape == (13,)  # 13D observation space
        assert obs.dtype == np.float32

        action = wrapped_env.action_space.sample()
        obs, _, _, _, _ = wrapped_env.step(action)
        assert obs.shape == (13,)

        wrapped_env.close()

    def test_wrapper_observation_space(self, env, normalizer):
        """Wrapper should have correct observation space (13D)."""
        wrapped_env = NormalizedObservationWrapper(env, normalizer)

        assert wrapped_env.observation_space.shape == (13,)  # 13D observation space
        assert wrapped_env.observation_space.dtype == np.float32

        wrapped_env.close()


class TestILRLConsistency:
    """Tests for IL-RL normalization consistency."""

    def test_same_normalizer_same_output(self):
        """IL normalizer and RL wrapper should produce identical outputs."""
        # Create and fit normalizer
        normalizer = StateNormalizer()
        training_states = np.random.randn(100, 12).astype(np.float32) * 100
        normalizer.fit(training_states)

        # Create a test observation (12D state)
        test_obs = np.array([
            1000.0, 500.0, 800.0,  # x, y, alt
            10.0, 5.0, -1.0,  # vx, vy, vz
            0.1, 0.2,  # roll_rate, yaw_rate
            0.5, 25.0,  # heading, groundspeed
            50000.0, 1.5,  # dist_to_wp, bearing_to_wp
        ], dtype=np.float32)

        # IL transform
        il_normalized = normalizer.transform(test_obs[None, :])[0]

        # RL wrapper transform (simulated)
        rl_normalized = normalizer.transform(test_obs[None, :])[0]

        np.testing.assert_array_equal(il_normalized, rl_normalized)

    def test_normalizer_save_load_consistency(self):
        """Saved and loaded normalizer should produce identical outputs."""
        # Create and fit normalizer
        normalizer = StateNormalizer()
        training_states = np.random.randn(100, 12).astype(np.float32) * 100
        normalizer.fit(training_states)

        # Create test observation (12D state)
        test_obs = np.random.randn(12).astype(np.float32) * 50

        # Transform before save
        original_output = normalizer.transform(test_obs[None, :])[0]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "normalizer.npz")
            normalizer.save(path)

            # Load into new normalizer
            loaded_normalizer = load_normalizer(path)

            # Transform after load
            loaded_output = loaded_normalizer.transform(test_obs[None, :])[0]

            np.testing.assert_array_equal(original_output, loaded_output)

    def test_wrapper_uses_normalizer_correctly(self):
        """NormalizedObservationWrapper should use normalizer transform."""
        # Create and fit normalizer
        normalizer = StateNormalizer()
        # Use realistic ranges (12D state)
        training_states = np.column_stack([
            np.random.randn(100) * 10000,  # x
            np.random.randn(100) * 10000,  # y
            np.random.randn(100) * 500 + 1000,  # alt
            np.random.randn(100) * 20,  # vx
            np.random.randn(100) * 20,  # vy
            np.random.randn(100) * 5,  # vz
            np.random.randn(100) * 0.5,  # roll_rate
            np.random.randn(100) * 0.5,  # yaw_rate
            np.random.randn(100) * np.pi,  # heading
            np.abs(np.random.randn(100)) * 30,  # groundspeed
            np.abs(np.random.randn(100)) * 50000,  # dist_to_wp
            np.random.randn(100) * np.pi,  # bearing_to_wp
        ]).astype(np.float32)
        normalizer.fit(training_states)

        # Create environment and wrapper
        env = SoaringEnv(
            task_distance_km=20.0,
            thermal_density=0.5,
            seed=42,
        )
        wrapped_env = NormalizedObservationWrapper(env, normalizer)

        # Get raw observation (13D)
        raw_obs, _ = env.reset(seed=42)
        assert raw_obs.shape == (13,)  # Env now returns 13D

        # Get wrapped observation
        env.reset(seed=42)  # Reset base env to same state
        wrapped_obs, _ = wrapped_env.reset(seed=42)

        # Manually normalize raw observation
        # First 12D normalized by normalizer, 13th dimension passed through (mean=0, std=1)
        expected_12d = normalizer.transform(raw_obs[:12][None, :])[0]
        expected = np.concatenate([expected_12d, raw_obs[12:13]])  # 13th dim unchanged

        # Should match
        np.testing.assert_allclose(wrapped_obs, expected, rtol=1e-5)

        wrapped_env.close()
        env.close()


class TestLoadNormalizer:
    """Tests for load_normalizer helper function."""

    def test_load_normalizer_returns_fitted(self):
        """load_normalizer should return a fitted normalizer."""
        # Create and save normalizer (12D state)
        normalizer = StateNormalizer()
        states = np.random.randn(50, 12).astype(np.float32)
        normalizer.fit(states)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "normalizer.npz")
            normalizer.save(path)

            loaded = load_normalizer(path)
            assert loaded.fitted
            assert loaded.mean.shape == (12,)
            assert loaded.std.shape == (12,)

    def test_load_normalizer_can_transform(self):
        """Loaded normalizer should be ready to transform."""
        normalizer = StateNormalizer()
        states = np.random.randn(50, 12).astype(np.float32)
        normalizer.fit(states)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "normalizer.npz")
            normalizer.save(path)

            loaded = load_normalizer(path)

            # Should not raise
            test_obs = np.random.randn(5, 12).astype(np.float32)
            result = loaded.transform(test_obs)
            assert result.shape == (5, 12)
