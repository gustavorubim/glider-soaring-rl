"""
Train/validation/test split utilities for flight data.

Ensures proper separation to avoid data leakage.
"""

import random
from dataclasses import dataclass
from typing import Optional

from .loader import FlightDataLoader


@dataclass
class DataSplits:
    """Container for train/val/test flight IDs."""
    train_ids: list[int]
    val_ids: list[int]
    test_ids: list[int]

    @property
    def n_train(self) -> int:
        return len(self.train_ids)

    @property
    def n_val(self) -> int:
        return len(self.val_ids)

    @property
    def n_test(self) -> int:
        return len(self.test_ids)

    @property
    def n_total(self) -> int:
        return self.n_train + self.n_val + self.n_test

    def __repr__(self) -> str:
        return (
            f"DataSplits(train={self.n_train}, val={self.n_val}, "
            f"test={self.n_test}, total={self.n_total})"
        )


def create_splits(
    flight_ids: list[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    shuffle: bool = True,
) -> DataSplits:
    """
    Split flight IDs into train/val/test sets.

    Args:
        flight_ids: List of flight IDs to split
        train_ratio: Fraction for training (default 0.70)
        val_ratio: Fraction for validation (default 0.15)
        test_ratio: Fraction for testing (default 0.15)
        random_seed: Random seed for reproducibility
        shuffle: Whether to shuffle before splitting

    Returns:
        DataSplits with train, val, and test flight IDs

    Note:
        Ratios must sum to 1.0
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"

    # Create a copy to avoid modifying the input
    ids = list(flight_ids)

    if shuffle:
        rng = random.Random(random_seed)
        rng.shuffle(ids)

    n_total = len(ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    # n_test gets the remainder to ensure we use all data

    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]

    return DataSplits(
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
    )


def create_splits_from_db(
    db_path: str = "fl_weglide.sqlite",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    min_fixes: int = 100,
) -> DataSplits:
    """
    Create splits directly from database.

    Args:
        db_path: Path to SQLite database
        train_ratio: Fraction for training
        val_ratio: Fraction for validation
        test_ratio: Fraction for testing
        random_seed: Random seed for reproducibility
        min_fixes: Minimum number of fixes required per flight

    Returns:
        DataSplits with train, val, and test flight IDs
    """
    loader = FlightDataLoader(db_path)
    flight_ids = loader.get_florida_flight_ids()

    # Filter by minimum fixes
    if min_fixes > 0:
        valid_ids = []
        for fid in flight_ids:
            flight = loader.load_flight(fid)
            if flight is not None and flight.n_fixes >= min_fixes:
                valid_ids.append(fid)
        flight_ids = valid_ids

    return create_splits(
        flight_ids,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
    )


def save_splits(splits: DataSplits, path: str):
    """
    Save splits to a JSON file.

    Args:
        splits: DataSplits object
        path: Output file path
    """
    import json
    with open(path, 'w') as f:
        json.dump({
            'train_ids': splits.train_ids,
            'val_ids': splits.val_ids,
            'test_ids': splits.test_ids,
        }, f, indent=2)


def load_splits(path: str) -> DataSplits:
    """
    Load splits from a JSON file.

    Args:
        path: Input file path

    Returns:
        DataSplits object
    """
    import json
    with open(path, 'r') as f:
        data = json.load(f)
    return DataSplits(
        train_ids=data['train_ids'],
        val_ids=data['val_ids'],
        test_ids=data['test_ids'],
    )


def get_split_statistics(
    splits: DataSplits,
    db_path: str = "fl_weglide.sqlite"
) -> dict:
    """
    Compute statistics for each split.

    Args:
        splits: DataSplits object
        db_path: Path to SQLite database

    Returns:
        Dictionary with statistics for each split
    """
    loader = FlightDataLoader(db_path)

    def compute_stats(flight_ids: list[int]) -> dict:
        total_fixes = 0
        total_thermals = 0
        durations = []

        for fid in flight_ids:
            flight = loader.load_flight(fid)
            if flight is not None:
                total_fixes += flight.n_fixes
                total_thermals += flight.n_thermals
                durations.append(flight.duration_s)

        return {
            'n_flights': len(flight_ids),
            'total_fixes': total_fixes,
            'total_thermals': total_thermals,
            'avg_duration_min': sum(durations) / len(durations) / 60 if durations else 0,
            'total_duration_hours': sum(durations) / 3600 if durations else 0,
        }

    return {
        'train': compute_stats(splits.train_ids),
        'val': compute_stats(splits.val_ids),
        'test': compute_stats(splits.test_ids),
    }
