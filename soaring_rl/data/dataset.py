"""
PyTorch Dataset for soaring flight sequences.

Creates sliding window samples for training sequence models.
"""

from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .loader import FlightDataLoader, FlightData
from .preprocessing import FeatureEngineering, ProcessedFlight, StateNormalizer


class SoaringSequenceDataset(Dataset):
    """
    PyTorch Dataset for soaring flight sequences.

    Creates sliding window samples from flight trajectories for
    training sequence models (LSTM, Transformer).

    Each sample contains:
    - states: [seq_len, state_dim] tensor of normalized state features
    - actions: [seq_len, action_dim] tensor of action labels
    - thermal_mask: [seq_len] tensor indicating thermal segments

    Usage:
        dataset = SoaringSequenceDataset(
            flight_ids=[1, 2, 3],
            db_path="fl_weglide.sqlite",
            seq_len=64,
            stride=16
        )
        states, actions, mask = dataset[0]
    """

    # State feature dimensions (12D)
    STATE_DIM = 12
    # Action dimensions (2D: bank, pitch)
    ACTION_DIM = 2

    def __init__(
        self,
        flight_ids: list[int],
        db_path: str = "fl_weglide.sqlite",
        seq_len: int = 64,
        stride: int = 16,
        normalizer: Optional[StateNormalizer] = None,
        augment: bool = False,
    ):
        """
        Initialize dataset.

        Args:
            flight_ids: List of flight IDs to include
            db_path: Path to SQLite database
            seq_len: Sequence length for each sample
            stride: Stride between consecutive samples (overlap = seq_len - stride)
            normalizer: Optional pre-fitted StateNormalizer
            augment: Whether to apply data augmentation
        """
        self.seq_len = seq_len
        self.stride = stride
        self.augment = augment

        # Load and process flights
        loader = FlightDataLoader(db_path)
        feature_eng = FeatureEngineering()

        self.processed_flights: list[ProcessedFlight] = []
        for fid in flight_ids:
            flight = loader.load_flight(fid)
            if flight is not None:
                processed = feature_eng.process_flight(flight)
                if processed is not None and processed.n_samples >= seq_len:
                    self.processed_flights.append(processed)

        if not self.processed_flights:
            raise ValueError(f"No valid flights found for IDs: {flight_ids[:5]}...")

        # Build sample index: (flight_idx, start_idx)
        self.samples: list[tuple[int, int]] = []
        for flight_idx, flight in enumerate(self.processed_flights):
            n_samples = (flight.n_samples - seq_len) // stride + 1
            for i in range(n_samples):
                start_idx = i * stride
                self.samples.append((flight_idx, start_idx))

        # Fit or use provided normalizer
        if normalizer is not None:
            self.normalizer = normalizer
        else:
            self.normalizer = StateNormalizer()
            all_states = np.concatenate([
                f.get_state_array() for f in self.processed_flights
            ], axis=0)
            self.normalizer.fit(all_states)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a single sample.

        Args:
            idx: Sample index

        Returns:
            Tuple of (states, actions, thermal_mask):
            - states: [seq_len, 12] normalized state features
            - actions: [seq_len, 2] action labels
            - thermal_mask: [seq_len] binary thermal indicator
        """
        flight_idx, start_idx = self.samples[idx]
        flight = self.processed_flights[flight_idx]

        end_idx = start_idx + self.seq_len

        # Extract sequence
        states = flight.get_state_array()[start_idx:end_idx]
        actions = flight.get_action_array()[start_idx:end_idx]
        thermal_mask = flight.in_thermal[start_idx:end_idx]

        # Normalize states
        states = self.normalizer.transform(states)

        # Apply augmentation
        if self.augment:
            states, actions = self._augment(states, actions)

        # Convert to tensors
        states = torch.from_numpy(states).float()
        actions = torch.from_numpy(actions).float()
        thermal_mask = torch.from_numpy(thermal_mask).float()

        return states, actions, thermal_mask

    def _augment(
        self,
        states: np.ndarray,
        actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Apply data augmentation.

        Augmentations:
        - Random rotation of x,y coordinates (preserves relative motion)
        - Small Gaussian noise on states
        - Random time reversal (for non-thermal segments)
        """
        # Random rotation angle
        theta = np.random.uniform(0, 2 * np.pi)
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        # Rotate position (columns 0, 1)
        x, y = states[:, 0].copy(), states[:, 1].copy()
        states[:, 0] = x * cos_t - y * sin_t
        states[:, 1] = x * sin_t + y * cos_t

        # Rotate velocity (columns 3, 4)
        vx, vy = states[:, 3].copy(), states[:, 4].copy()
        states[:, 3] = vx * cos_t - vy * sin_t
        states[:, 4] = vx * sin_t + vy * cos_t

        # Rotate heading (column 8) and bearing (column 11); wrap to [-pi, pi]
        states[:, 8] = ((states[:, 8] + theta + np.pi) % (2 * np.pi)) - np.pi
        states[:, 11] = ((states[:, 11] + theta + np.pi) % (2 * np.pi)) - np.pi

        # Add small noise (skip position to maintain consistency)
        noise_std = 0.01
        noise_mask = np.ones(states.shape[1], dtype=bool)
        noise_mask[0:2] = False  # Don't add noise to position
        states[:, noise_mask] += np.random.normal(0, noise_std, states[:, noise_mask].shape)

        return states, actions

    def get_normalizer(self) -> StateNormalizer:
        """Get the state normalizer for use with other datasets."""
        return self.normalizer

    @property
    def state_dim(self) -> int:
        return self.STATE_DIM

    @property
    def action_dim(self) -> int:
        return self.ACTION_DIM


class SoaringFullFlightDataset(Dataset):
    """
    Dataset that returns full flights instead of fixed-length windows.

    Useful for evaluation where we want to test on complete trajectories.
    Uses padding to handle variable-length sequences.
    """

    def __init__(
        self,
        flight_ids: list[int],
        db_path: str = "fl_weglide.sqlite",
        normalizer: Optional[StateNormalizer] = None,
        max_len: Optional[int] = None,
    ):
        """
        Initialize dataset.

        Args:
            flight_ids: List of flight IDs
            db_path: Path to SQLite database
            normalizer: StateNormalizer (required, should be from training set)
            max_len: Maximum sequence length (truncates longer flights)
        """
        self.max_len = max_len

        # Load and process flights
        loader = FlightDataLoader(db_path)
        feature_eng = FeatureEngineering()

        self.processed_flights: list[ProcessedFlight] = []
        for fid in flight_ids:
            flight = loader.load_flight(fid)
            if flight is not None:
                processed = feature_eng.process_flight(flight)
                if processed is not None and processed.n_samples >= 100:
                    self.processed_flights.append(processed)

        if normalizer is None:
            raise ValueError("Normalizer required for full flight dataset")
        self.normalizer = normalizer

    def __len__(self) -> int:
        return len(self.processed_flights)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Get a full flight.

        Returns:
            Tuple of (states, actions, thermal_mask, length):
            - states: [max_len, 12] padded state features
            - actions: [max_len, 2] padded action labels
            - thermal_mask: [max_len] padded thermal indicator
            - length: Actual sequence length (before padding)
        """
        flight = self.processed_flights[idx]

        states = flight.get_state_array()
        actions = flight.get_action_array()
        thermal_mask = flight.in_thermal

        # Truncate if needed
        length = len(states)
        if self.max_len is not None and length > self.max_len:
            states = states[:self.max_len]
            actions = actions[:self.max_len]
            thermal_mask = thermal_mask[:self.max_len]
            length = self.max_len

        # Normalize
        states = self.normalizer.transform(states)

        # Convert to tensors
        states = torch.from_numpy(states).float()
        actions = torch.from_numpy(actions).float()
        thermal_mask = torch.from_numpy(thermal_mask).float()

        return states, actions, thermal_mask, length


def collate_variable_length(batch):
    """
    Collate function for variable-length sequences.

    Pads sequences to the maximum length in the batch.
    """
    states_list, actions_list, masks_list, lengths = zip(*batch)

    max_len = max(lengths)

    # Pad sequences
    padded_states = torch.zeros(len(batch), max_len, states_list[0].shape[-1])
    padded_actions = torch.zeros(len(batch), max_len, actions_list[0].shape[-1])
    padded_masks = torch.zeros(len(batch), max_len)

    for i, (s, a, m, l) in enumerate(batch):
        padded_states[i, :l] = s
        padded_actions[i, :l] = a
        padded_masks[i, :l] = m

    lengths = torch.tensor(lengths, dtype=torch.long)

    return padded_states, padded_actions, padded_masks, lengths
