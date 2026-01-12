"""
Training loop for thermal prediction.

Implements training with early stopping, checkpointing, and TensorBoard logging.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ThermalTrainer:
    """
    Trainer for thermal prediction model.

    Handles training loop, validation, checkpointing, and logging.

    Usage:
        trainer = ThermalTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            checkpoint_dir="checkpoints/thermal_pred",
        )
        trainer.train(epochs=100)
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        checkpoint_dir: str = "checkpoints/thermal_pred",
        tensorboard_dir: Optional[str] = "tensorboard_logs/thermal_pred",
        device: str = "auto",
        early_stopping_patience: int = 15,
        scheduler_type: str = "plateau",
    ):
        """
        Initialize trainer.

        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Loss function
            lr: Learning rate
            weight_decay: L2 regularization
            checkpoint_dir: Directory for saving checkpoints
            tensorboard_dir: Directory for TensorBoard logs (None to disable)
            device: 'cuda', 'cpu', or 'auto'
            early_stopping_patience: Epochs without improvement before stopping
            scheduler_type: 'plateau' or 'cosine'
        """
        # Device setup
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # Model and data
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        # Learning rate scheduler
        if scheduler_type == "plateau":
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=0.5,
                patience=5,
                verbose=True,
            )
        elif scheduler_type == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=100,
                eta_min=1e-6,
            )
        else:
            self.scheduler = None

        self.scheduler_type = scheduler_type

        # Checkpointing
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        self.writer = None
        if tensorboard_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tensorboard_dir = Path(tensorboard_dir)
                self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
                self.writer = SummaryWriter(str(self.tensorboard_dir))
            except ImportError:
                logger.warning("TensorBoard not available")

        # Training state
        self.early_stopping_patience = early_stopping_patience
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0
        self.current_epoch = 0
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
        }

    def train(self, epochs: int) -> Dict:
        """
        Run training loop.

        Args:
            epochs: Number of epochs to train

        Returns:
            Training history dictionary
        """
        logger.info(f"Starting training for {epochs} epochs")
        logger.info(f"Train samples: {len(self.train_loader.dataset)}")
        logger.info(f"Val samples: {len(self.val_loader.dataset)}")

        for epoch in range(epochs):
            self.current_epoch = epoch

            # Training phase
            train_loss = self._train_epoch()

            # Validation phase
            val_loss, val_metrics = self._validate()

            # Update history
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["learning_rate"].append(current_lr)

            # Log to TensorBoard
            if self.writer:
                self.writer.add_scalar("Loss/train", train_loss, epoch)
                self.writer.add_scalar("Loss/val", val_loss, epoch)
                self.writer.add_scalar("LearningRate", current_lr, epoch)
                for key, value in val_metrics.items():
                    self.writer.add_scalar(f"Metrics/{key}", value, epoch)

            # Learning rate scheduler step
            if self.scheduler_type == "plateau":
                self.scheduler.step(val_loss)
            elif self.scheduler_type == "cosine":
                self.scheduler.step()

            # Logging
            logger.info(
                f"Epoch {epoch + 1}/{epochs} - "
                f"Train Loss: {train_loss:.6f}, "
                f"Val Loss: {val_loss:.6f}, "
                f"LR: {current_lr:.2e}"
            )

            # Checkpointing
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self._save_checkpoint("best_model.pt")
                logger.info(f"  New best model saved (val_loss={val_loss:.6f})")
            else:
                self.epochs_without_improvement += 1

            # Early stopping
            if self.epochs_without_improvement >= self.early_stopping_patience:
                logger.info(f"Early stopping after {epoch + 1} epochs")
                break

        # Save final model and results
        self._save_checkpoint("final_model.pt")
        self._save_results()

        if self.writer:
            self.writer.close()

        return self.history

    def _train_epoch(self) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for X, y in pbar:
            X = X.to(self.device)
            y = y.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            pred = self.model(X)
            loss = self.criterion(pred, y)

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / n_batches

    @torch.no_grad()
    def _validate(self) -> tuple:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        # Metrics
        all_preds = []
        all_targets = []

        for X, y in self.val_loader:
            X = X.to(self.device)
            y = y.to(self.device)

            pred = self.model(X)
            loss = self.criterion(pred, y)

            total_loss += loss.item()
            n_batches += 1

            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())

        # Compute metrics
        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)
        metrics = self._compute_metrics(all_preds, all_targets)

        return total_loss / n_batches, metrics

    def _compute_metrics(self, preds: np.ndarray, targets: np.ndarray) -> Dict:
        """
        Compute evaluation metrics.

        Args:
            preds: Predicted probabilities (N, 1, H, W)
            targets: Ground truth (N, 1, H, W)

        Returns:
            Dictionary of metrics
        """
        # Flatten for metrics
        preds_flat = preds.flatten()
        targets_flat = targets.flatten()

        # Binary predictions
        preds_binary = (preds_flat > 0.5).astype(float)

        # True positives, false positives, etc.
        tp = np.sum((preds_binary == 1) & (targets_flat == 1))
        fp = np.sum((preds_binary == 1) & (targets_flat == 0))
        fn = np.sum((preds_binary == 0) & (targets_flat == 1))
        tn = np.sum((preds_binary == 0) & (targets_flat == 0))

        # Metrics
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        # IoU (Intersection over Union)
        intersection = np.sum(preds_binary * targets_flat)
        union = np.sum(preds_binary) + np.sum(targets_flat) - intersection
        iou = intersection / (union + 1e-8)

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "iou": iou,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    def _save_checkpoint(self, filename: str) -> None:
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "history": self.history,
        }
        torch.save(checkpoint, self.checkpoint_dir / filename)

    def _save_results(self) -> None:
        """Save training results to JSON."""
        results = {
            "best_val_loss": self.best_val_loss,
            "epochs_trained": self.current_epoch + 1,
            "history": self.history,
        }
        with open(self.checkpoint_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2)

    def load_checkpoint(self, path: str) -> None:
        """
        Load model from checkpoint.

        Args:
            path: Path to checkpoint file
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.history = checkpoint["history"]
        logger.info(f"Loaded checkpoint from {path}")

    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """
        Evaluate model on test set.

        Args:
            test_loader: Test data loader

        Returns:
            Dictionary of test metrics
        """
        self.model.eval()
        all_preds = []
        all_targets = []

        for X, y in test_loader:
            X = X.to(self.device)
            pred = self.model(X)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.numpy())

        all_preds = np.concatenate(all_preds, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)

        return self._compute_metrics(all_preds, all_targets)
