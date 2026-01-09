"""
Loss functions for behavioral cloning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCLoss(nn.Module):
    """
    Multi-component loss for behavioral cloning.

    Components:
    - Action prediction MSE (bank and pitch)
    - Smoothness regularization (penalize jerk)
    - Optional thermal decision auxiliary loss
    """

    def __init__(
        self,
        bank_weight: float = 1.0,
        pitch_weight: float = 0.5,
        smoothness_weight: float = 0.01,
    ):
        """
        Initialize BC loss.

        Args:
            bank_weight: Weight for bank angle loss
            pitch_weight: Weight for pitch angle loss
            smoothness_weight: Weight for smoothness regularization
        """
        super().__init__()
        self.bank_weight = bank_weight
        self.pitch_weight = pitch_weight
        self.smoothness_weight = smoothness_weight

    def forward(
        self,
        pred_actions: torch.Tensor,
        target_actions: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute BC loss.

        Args:
            pred_actions: Predicted actions [batch, seq_len, 2]
            target_actions: Target actions [batch, seq_len, 2]
            mask: Optional mask for valid timesteps [batch, seq_len]

        Returns:
            Tuple of (total_loss, loss_dict)
        """
        if mask is None:
            mask = torch.ones_like(pred_actions[:, :, 0])

        # Expand mask for action dimensions
        mask_expanded = mask.unsqueeze(-1)  # [batch, seq_len, 1]

        # Bank angle loss (first action dimension)
        bank_pred = pred_actions[:, :, 0]
        bank_target = target_actions[:, :, 0]
        bank_loss = F.mse_loss(bank_pred * mask, bank_target * mask)

        # Pitch loss (second action dimension)
        pitch_pred = pred_actions[:, :, 1]
        pitch_target = target_actions[:, :, 1]
        pitch_loss = F.mse_loss(pitch_pred * mask, pitch_target * mask)

        # Smoothness loss: penalize large changes between consecutive actions
        action_diff = torch.diff(pred_actions, dim=1)  # [batch, seq_len-1, 2]
        smoothness_loss = torch.mean(action_diff ** 2)

        # Total loss
        total_loss = (
            self.bank_weight * bank_loss +
            self.pitch_weight * pitch_loss +
            self.smoothness_weight * smoothness_loss
        )

        loss_dict = {
            'total': total_loss.item(),
            'bank': bank_loss.item(),
            'pitch': pitch_loss.item(),
            'smoothness': smoothness_loss.item(),
        }

        return total_loss, loss_dict


class ThermalAuxiliaryLoss(nn.Module):
    """
    Auxiliary loss for thermal detection.

    Predicts whether the agent is in a thermal based on state.
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        features: torch.Tensor,
        thermal_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute thermal prediction loss.

        Args:
            features: Hidden features [batch, seq_len, hidden_dim]
            thermal_mask: Ground truth thermal mask [batch, seq_len]

        Returns:
            Binary cross-entropy loss
        """
        pred = self.classifier(features).squeeze(-1)  # [batch, seq_len]
        return F.binary_cross_entropy(pred, thermal_mask)
