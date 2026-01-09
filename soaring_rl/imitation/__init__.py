"""Imitation learning (behavioral cloning) for soaring."""

from .bc_trainer import BCTrainer
from .losses import BCLoss
from .metrics import compute_il_metrics

__all__ = ["BCTrainer", "BCLoss", "compute_il_metrics"]
