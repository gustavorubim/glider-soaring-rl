"""
Loss functions for thermal prediction.

Handles class imbalance where most grid cells have no thermals.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification with class imbalance.

    Focuses learning on hard examples by downweighting easy negatives.

    FL(p) = -alpha * (1-p)^gamma * log(p)   for positive class
    FL(p) = -(1-alpha) * p^gamma * log(1-p)  for negative class

    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        """
        Initialize Focal Loss.

        Args:
            alpha: Weighting factor for positive class (0.25 typical for imbalanced)
            gamma: Focusing parameter (2.0 typical, higher = more focus on hard examples)
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Focal Loss.

        Args:
            pred: Predicted probabilities (B, 1, H, W) in [0, 1]
            target: Ground truth (B, 1, H, W) in {0, 1}

        Returns:
            Focal loss value
        """
        # Clip predictions for numerical stability
        pred = torch.clamp(pred, min=1e-7, max=1 - 1e-7)

        # Compute binary cross-entropy
        bce = F.binary_cross_entropy(pred, target, reduction="none")

        # Compute focal weight
        pt = torch.where(target == 1, pred, 1 - pred)
        focal_weight = (1 - pt) ** self.gamma

        # Apply alpha weighting
        alpha_weight = torch.where(target == 1, self.alpha, 1 - self.alpha)

        # Compute focal loss
        loss = alpha_weight * focal_weight * bce

        # Apply reduction
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class DiceLoss(nn.Module):
    """
    Dice Loss for spatial overlap.

    Dice coefficient measures overlap between prediction and ground truth.
    Dice Loss = 1 - Dice coefficient

    Works well for imbalanced segmentation problems.
    """

    def __init__(
        self,
        smooth: float = 1e-6,
        square: bool = False,
    ):
        """
        Initialize Dice Loss.

        Args:
            smooth: Smoothing factor to prevent division by zero
            square: If True, use squared denominator (Dice-Sorensen variant)
        """
        super().__init__()
        self.smooth = smooth
        self.square = square

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice Loss.

        Args:
            pred: Predicted probabilities (B, 1, H, W) in [0, 1]
            target: Ground truth (B, 1, H, W) in {0, 1}

        Returns:
            Dice loss value
        """
        # Flatten spatial dimensions
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        # Compute intersection and union
        intersection = (pred_flat * target_flat).sum()

        if self.square:
            union = (pred_flat ** 2).sum() + (target_flat ** 2).sum()
        else:
            union = pred_flat.sum() + target_flat.sum()

        # Compute Dice coefficient
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return 1.0 - dice


class TverskyLoss(nn.Module):
    """
    Tversky Loss - generalization of Dice Loss with adjustable FP/FN weights.

    Useful when false negatives are more costly than false positives
    (e.g., we don't want to miss thermals).

    Tversky index = TP / (TP + alpha*FP + beta*FN)
    When alpha=beta=0.5, this is equivalent to Dice Loss.
    """

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        smooth: float = 1e-6,
    ):
        """
        Initialize Tversky Loss.

        Args:
            alpha: Weight for false positives (lower = less penalty for FP)
            beta: Weight for false negatives (higher = more penalty for FN)
            smooth: Smoothing factor
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute Tversky Loss.

        Args:
            pred: Predicted probabilities (B, 1, H, W) in [0, 1]
            target: Ground truth (B, 1, H, W) in {0, 1}

        Returns:
            Tversky loss value
        """
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        # True positives, false positives, false negatives
        tp = (pred_flat * target_flat).sum()
        fp = (pred_flat * (1 - target_flat)).sum()
        fn = ((1 - pred_flat) * target_flat).sum()

        # Tversky index
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )

        return 1.0 - tversky


class CombinedLoss(nn.Module):
    """
    Combined loss for thermal prediction.

    Combines Focal Loss (for class imbalance) with Dice Loss (for spatial overlap).
    """

    def __init__(
        self,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        """
        Initialize Combined Loss.

        Args:
            focal_weight: Weight for Focal Loss component
            dice_weight: Weight for Dice Loss component
            focal_alpha: Alpha parameter for Focal Loss
            focal_gamma: Gamma parameter for Focal Loss
        """
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice_loss = DiceLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.

        Args:
            pred: Predicted probabilities (B, 1, H, W) in [0, 1]
            target: Ground truth (B, 1, H, W) in {0, 1}

        Returns:
            Combined loss value
        """
        focal = self.focal_loss(pred, target)
        dice = self.dice_loss(pred, target)

        return self.focal_weight * focal + self.dice_weight * dice


class BCEWithLogitsLoss(nn.Module):
    """
    Binary Cross-Entropy with class weighting.

    Wrapper around PyTorch BCE that handles class imbalance.
    """

    def __init__(self, pos_weight: float = 10.0):
        """
        Initialize BCE with class weighting.

        Args:
            pos_weight: Weight for positive class (higher = more emphasis on positives)
        """
        super().__init__()
        self.pos_weight = torch.tensor([pos_weight])

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute weighted BCE loss.

        Note: pred should be logits (before sigmoid) for this loss.
        If using with sigmoid outputs, use BCELoss instead.
        """
        # Move pos_weight to same device as pred
        pos_weight = self.pos_weight.to(pred.device)

        return F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=pos_weight
        )
