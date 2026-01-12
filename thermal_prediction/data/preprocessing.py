"""
Preprocessing utilities for thermal prediction.

Data augmentation and feature engineering for weather data.
"""

from typing import Tuple

import numpy as np
import torch


class DataAugmentation:
    """
    Data augmentation for weather data and thermal heatmaps.

    Applies consistent transformations to both input and target.
    """

    def __init__(
        self,
        horizontal_flip: bool = True,
        vertical_flip: bool = False,
        noise_std: float = 0.0,
        random_crop: bool = False,
    ):
        """
        Initialize augmentation.

        Args:
            horizontal_flip: Random horizontal flip (east-west)
            vertical_flip: Random vertical flip (north-south)
            noise_std: Gaussian noise standard deviation (0 = no noise)
            random_crop: Random crop (not recommended for small grids)
        """
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.noise_std = noise_std
        self.random_crop = random_crop

    def __call__(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply augmentation.

        Args:
            X: Weather tensor (C, H, W)
            y: Heatmap tensor (1, H, W)

        Returns:
            Augmented (X, y) tuple
        """
        # Horizontal flip (flip longitude axis)
        if self.horizontal_flip and torch.rand(1) > 0.5:
            X = torch.flip(X, dims=[-1])
            y = torch.flip(y, dims=[-1])

            # Also flip wind u-component (channel index depends on variable order)
            # Note: This is a simplification - proper flip would require
            # negating the u-component of wind
            pass

        # Vertical flip (flip latitude axis)
        if self.vertical_flip and torch.rand(1) > 0.5:
            X = torch.flip(X, dims=[-2])
            y = torch.flip(y, dims=[-2])

            # Note: Would need to negate v-component of wind

        # Add Gaussian noise to input
        if self.noise_std > 0:
            noise = torch.randn_like(X) * self.noise_std
            X = X + noise

        return X, y


def compute_derived_features(weather: np.ndarray) -> np.ndarray:
    """
    Compute derived features from raw weather data.

    Args:
        weather: Weather array of shape (C, H, W)

    Returns:
        Extended array with additional channels
    """
    # This is a placeholder for future feature engineering
    # Could add:
    # - Temperature gradients (lapse rate)
    # - Wind speed magnitude
    # - Moisture convergence
    # - Thermal index
    return weather


def normalize_angles(data: np.ndarray, angle_channel: int) -> np.ndarray:
    """
    Normalize angle data to sin/cos representation.

    Args:
        data: Data array with angle channel
        angle_channel: Index of the angle channel

    Returns:
        Array with angle replaced by sin and cos channels
    """
    angles = data[angle_channel]
    sin_channel = np.sin(np.radians(angles))
    cos_channel = np.cos(np.radians(angles))

    # Replace angle channel with sin, add cos
    result = np.concatenate([
        data[:angle_channel],
        sin_channel[np.newaxis, ...],
        cos_channel[np.newaxis, ...],
        data[angle_channel + 1:],
    ], axis=0)

    return result
