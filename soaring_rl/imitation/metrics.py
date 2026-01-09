"""
Evaluation metrics for imitation learning.
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ILMetrics:
    """Container for imitation learning metrics."""
    action_mse: float
    bank_mse: float
    pitch_mse: float
    action_mae: float
    bank_mae: float
    pitch_mae: float
    action_correlation: float
    smoothness: float

    def __repr__(self) -> str:
        return (
            f"ILMetrics(\n"
            f"  action_mse={self.action_mse:.4f},\n"
            f"  bank_mse={self.bank_mse:.4f},\n"
            f"  pitch_mse={self.pitch_mse:.4f},\n"
            f"  action_mae={self.action_mae:.4f},\n"
            f"  action_correlation={self.action_correlation:.4f},\n"
            f"  smoothness={self.smoothness:.4f}\n"
            f")"
        )

    def to_dict(self) -> dict:
        return {
            'action_mse': self.action_mse,
            'bank_mse': self.bank_mse,
            'pitch_mse': self.pitch_mse,
            'action_mae': self.action_mae,
            'bank_mae': self.bank_mae,
            'pitch_mae': self.pitch_mae,
            'action_correlation': self.action_correlation,
            'smoothness': self.smoothness,
        }


def compute_il_metrics(
    pred_actions: np.ndarray,
    target_actions: np.ndarray,
    mask: np.ndarray = None
) -> ILMetrics:
    """
    Compute comprehensive IL evaluation metrics.

    Args:
        pred_actions: Predicted actions [N, 2] or [B, T, 2]
        target_actions: Target actions [N, 2] or [B, T, 2]
        mask: Optional mask for valid timesteps

    Returns:
        ILMetrics with all computed metrics
    """
    # Flatten if batched
    if pred_actions.ndim == 3:
        pred_actions = pred_actions.reshape(-1, 2)
        target_actions = target_actions.reshape(-1, 2)
        if mask is not None:
            mask = mask.reshape(-1)

    if mask is not None:
        valid_idx = mask > 0.5
        pred_actions = pred_actions[valid_idx]
        target_actions = target_actions[valid_idx]

    # MSE
    mse = np.mean((pred_actions - target_actions) ** 2)
    bank_mse = np.mean((pred_actions[:, 0] - target_actions[:, 0]) ** 2)
    pitch_mse = np.mean((pred_actions[:, 1] - target_actions[:, 1]) ** 2)

    # MAE
    mae = np.mean(np.abs(pred_actions - target_actions))
    bank_mae = np.mean(np.abs(pred_actions[:, 0] - target_actions[:, 0]))
    pitch_mae = np.mean(np.abs(pred_actions[:, 1] - target_actions[:, 1]))

    # Correlation (Pearson)
    pred_flat = pred_actions.flatten()
    target_flat = target_actions.flatten()
    correlation = np.corrcoef(pred_flat, target_flat)[0, 1]
    if np.isnan(correlation):
        correlation = 0.0

    # Smoothness (inverse of jerk)
    if len(pred_actions) > 1:
        action_diff = np.diff(pred_actions, axis=0)
        smoothness = 1.0 / (1.0 + np.mean(action_diff ** 2))
    else:
        smoothness = 1.0

    return ILMetrics(
        action_mse=float(mse),
        bank_mse=float(bank_mse),
        pitch_mse=float(pitch_mse),
        action_mae=float(mae),
        bank_mae=float(bank_mae),
        pitch_mae=float(pitch_mae),
        action_correlation=float(correlation),
        smoothness=float(smoothness),
    )


def compute_trajectory_error(
    pred_trajectory: np.ndarray,
    target_trajectory: np.ndarray
) -> dict:
    """
    Compute trajectory-level error metrics.

    Args:
        pred_trajectory: Predicted positions [T, 2] (x, y in meters)
        target_trajectory: Target positions [T, 2]

    Returns:
        Dictionary with trajectory metrics
    """
    # Average displacement error
    displacement = np.sqrt(np.sum((pred_trajectory - target_trajectory) ** 2, axis=1))
    ade = np.mean(displacement)

    # Final displacement error
    fde = displacement[-1]

    # Frechet distance (simplified approximation)
    # Full Frechet is O(n^2), this is a fast approximation
    frechet_approx = np.max(displacement)

    return {
        'average_displacement_error': float(ade),
        'final_displacement_error': float(fde),
        'max_displacement_error': float(frechet_approx),
    }


class MetricTracker:
    """
    Track and aggregate metrics during training.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all tracked metrics."""
        self._values = {}
        self._counts = {}

    def update(self, metrics: dict, count: int = 1):
        """
        Update tracked metrics.

        Args:
            metrics: Dictionary of metric names to values
            count: Number of samples this update represents
        """
        for name, value in metrics.items():
            if name not in self._values:
                self._values[name] = 0.0
                self._counts[name] = 0
            self._values[name] += value * count
            self._counts[name] += count

    def get(self, name: str) -> float:
        """Get averaged value for a metric."""
        if name not in self._values or self._counts[name] == 0:
            return 0.0
        return self._values[name] / self._counts[name]

    def get_all(self) -> dict:
        """Get all averaged metrics."""
        return {
            name: self._values[name] / self._counts[name]
            for name in self._values
            if self._counts[name] > 0
        }
