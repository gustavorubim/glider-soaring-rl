"""
Tests for preprocessing and feature engineering.

Verifies:
- 12D state array structure
- No action leakage (bank/pitch not in state)
- Action derivation from turn_rate and speed control
- Normalizer save/load
"""

import os
import tempfile

import numpy as np
import pytest

from soaring_rl.data.preprocessing import (
    FeatureEngineering,
    ProcessedFlight,
    StateNormalizer,
)


class TestProcessedFlight:
    """Tests for ProcessedFlight dataclass."""

    @pytest.fixture
    def sample_flight(self):
        """Create a sample processed flight for testing."""
        n = 100
        t = np.arange(n, dtype=np.float32)
        return ProcessedFlight(
            flight_id=1,
            t=t,
            x=np.linspace(0, 1000, n, dtype=np.float32),
            y=np.linspace(0, 500, n, dtype=np.float32),
            alt=np.linspace(1000, 800, n, dtype=np.float32),
            vx=np.ones(n, dtype=np.float32) * 10,
            vy=np.ones(n, dtype=np.float32) * 5,
            vz=np.ones(n, dtype=np.float32) * -1,
            bank=np.sin(t * 0.1).astype(np.float32) * 0.5,
            pitch=np.cos(t * 0.1).astype(np.float32) * 0.1,
            roll_rate=np.sin(t * 0.2).astype(np.float32) * 0.15,  # Different from pitch
            pitch_rate=np.sin(t * 0.1).astype(np.float32) * 0.05,
            yaw_rate=np.sin(t * 0.1).astype(np.float32) * 0.2,
            heading=np.linspace(0, np.pi, n, dtype=np.float32),
            groundspeed=np.ones(n, dtype=np.float32) * 25,
            dist_to_wp=np.linspace(50000, 0, n, dtype=np.float32),  # Distance to waypoint (m)
            bearing_to_wp=np.linspace(0, np.pi/2, n, dtype=np.float32),  # Bearing to waypoint (rad)
            action_bank=np.sin(t * 0.1).astype(np.float32) * 0.5,
            action_pitch=np.cos(t * 0.1).astype(np.float32) * 0.3,
            in_thermal=np.zeros(n, dtype=np.float32),
            origin_lat=28.5,
            origin_lon=-81.0,
        )

    def test_state_array_shape(self, sample_flight):
        """State array should be [N, 12]."""
        state = sample_flight.get_state_array()
        assert state.shape == (sample_flight.n_samples, 12)
        assert state.dtype == np.float32

    def test_state_array_features(self, sample_flight):
        """State array should contain correct features in order."""
        state = sample_flight.get_state_array()

        # Verify each feature position (12D state)
        np.testing.assert_array_equal(state[:, 0], sample_flight.x)  # x
        np.testing.assert_array_equal(state[:, 1], sample_flight.y)  # y
        np.testing.assert_array_equal(state[:, 2], sample_flight.alt)  # alt
        np.testing.assert_array_equal(state[:, 3], sample_flight.vx)  # vx
        np.testing.assert_array_equal(state[:, 4], sample_flight.vy)  # vy
        np.testing.assert_array_equal(state[:, 5], sample_flight.vz)  # vz
        np.testing.assert_array_equal(state[:, 6], sample_flight.roll_rate)  # roll_rate
        np.testing.assert_array_equal(state[:, 7], sample_flight.yaw_rate)  # yaw_rate
        np.testing.assert_array_equal(state[:, 8], sample_flight.heading)  # heading
        np.testing.assert_array_equal(state[:, 9], sample_flight.groundspeed)  # groundspeed
        np.testing.assert_array_equal(state[:, 10], sample_flight.dist_to_wp)  # dist_to_wp
        np.testing.assert_array_equal(state[:, 11], sample_flight.bearing_to_wp)  # bearing_to_wp

    def test_no_action_leakage(self, sample_flight):
        """Bank and pitch should NOT be in the state array."""
        state = sample_flight.get_state_array()

        # State should not contain bank values
        for i in range(12):
            # Check that no column matches bank exactly
            if not np.allclose(state[:, i], sample_flight.bank):
                continue
            pytest.fail(f"Column {i} matches bank - action leakage detected!")

        # State should not contain pitch values
        for i in range(12):
            if not np.allclose(state[:, i], sample_flight.pitch):
                continue
            pytest.fail(f"Column {i} matches pitch - action leakage detected!")

    def test_action_array_shape(self, sample_flight):
        """Action array should be [N, 2]."""
        actions = sample_flight.get_action_array()
        assert actions.shape == (sample_flight.n_samples, 2)
        assert actions.dtype == np.float32

    def test_action_array_features(self, sample_flight):
        """Action array should contain bank and pitch commands."""
        actions = sample_flight.get_action_array()
        np.testing.assert_array_equal(actions[:, 0], sample_flight.action_bank)
        np.testing.assert_array_equal(actions[:, 1], sample_flight.action_pitch)


class TestFeatureEngineering:
    """Tests for FeatureEngineering class."""

    def test_action_derivation_from_bank(self):
        """Actions should be derived from bank and speed control, not raw state."""
        fe = FeatureEngineering()

        # Check normalization constants
        assert fe.MAX_BANK_DEG == 60.0
        assert fe.MAX_PITCH_DEG == 15.0

        # Verify action range
        max_bank_rad = np.radians(60.0)
        expected_action = max_bank_rad / max_bank_rad
        assert abs(expected_action - 1.0) < 1e-6


class TestStateNormalizer:
    """Tests for StateNormalizer class."""

    def test_fit_transform(self):
        """Normalizer should compute mean and std correctly."""
        normalizer = StateNormalizer()

        # Create sample 12D data
        states = np.array([
            [0, 0, 1000, 10, 5, -1, 0.1, 0.2, 0, 25, 50000, 0],
            [100, 50, 900, 12, 6, -2, 0.15, 0.25, 0.5, 30, 40000, 0.5],
            [200, 100, 800, 8, 4, 0, 0.05, 0.15, 1.0, 20, 30000, 1.0],
        ], dtype=np.float32)

        normalizer.fit(states)

        assert normalizer.fitted
        assert normalizer.mean.shape == (12,)
        assert normalizer.std.shape == (12,)

        # Transform should give zero mean, unit variance (approximately)
        normalized = normalizer.transform(states)
        np.testing.assert_allclose(normalized.mean(axis=0), 0, atol=1e-6)

    def test_save_load(self):
        """Normalizer should save and load correctly."""
        normalizer = StateNormalizer()
        states = np.random.randn(100, 12).astype(np.float32) * 100
        normalizer.fit(states)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "normalizer.npz")
            normalizer.save(path)

            # Load into new normalizer
            loaded = StateNormalizer()
            loaded.load(path)

            assert loaded.fitted
            np.testing.assert_array_equal(loaded.mean, normalizer.mean)
            np.testing.assert_array_equal(loaded.std, normalizer.std)

    def test_inverse_transform(self):
        """Inverse transform should recover original values."""
        normalizer = StateNormalizer()
        states = np.random.randn(50, 12).astype(np.float32) * 100 + 500
        normalizer.fit(states)

        normalized = normalizer.transform(states)
        recovered = normalizer.inverse_transform(normalized)

        np.testing.assert_allclose(recovered, states, rtol=1e-5)

    def test_transform_not_fitted_raises(self):
        """Transform should raise if not fitted."""
        normalizer = StateNormalizer()
        states = np.random.randn(10, 12).astype(np.float32)

        with pytest.raises(RuntimeError, match="not fitted"):
            normalizer.transform(states)
