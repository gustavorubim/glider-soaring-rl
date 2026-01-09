"""
Behavioral Cloning trainer for soaring policies.

Trains a policy network to imitate expert pilot behavior
from recorded flight trajectories.
"""

import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from ..models.base import BasePolicy
from .losses import BCLoss
from .metrics import compute_il_metrics, MetricTracker, ILMetrics


def _get_next_run_dir(base_dir: str, prefix: str = "BC") -> Path:
    """
    Get the next available run directory with incrementing number.

    Creates directories like: BC_1, BC_2, BC_3, etc.

    Args:
        base_dir: Base directory for TensorBoard logs
        prefix: Prefix for run directories (default: "BC")

    Returns:
        Path to new unique run directory
    """
    base_path = Path(base_dir)
    base_path.mkdir(parents=True, exist_ok=True)

    # Find existing run directories
    pattern = re.compile(rf"^{prefix}_(\d+)$")
    max_num = 0

    for item in base_path.iterdir():
        if item.is_dir():
            match = pattern.match(item.name)
            if match:
                num = int(match.group(1))
                max_num = max(max_num, num)

    # Create next run directory
    next_num = max_num + 1
    run_dir = base_path / f"{prefix}_{next_num}"
    run_dir.mkdir(parents=True, exist_ok=True)

    return run_dir


class BCTrainer:
    """
    Behavioral Cloning trainer.

    Trains a policy network using supervised learning on
    expert flight demonstrations.

    Usage:
        trainer = BCTrainer(
            model=LSTMPolicy(),
            train_loader=train_loader,
            val_loader=val_loader,
        )
        trainer.train(epochs=100)
    """

    def __init__(
        self,
        model: BasePolicy,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        bank_weight: float = 1.0,
        pitch_weight: float = 0.5,
        smoothness_weight: float = 0.01,
        gradient_clip: float = 1.0,
        device: str = "auto",
        checkpoint_dir: str = "checkpoints/bc",
        tensorboard_log: str = "tensorboard_logs/bc",
    ):
        """
        Initialize BC trainer.

        Args:
            model: Policy network to train
            train_loader: DataLoader for training data
            val_loader: Optional DataLoader for validation
            lr: Learning rate
            weight_decay: L2 regularization weight
            bank_weight: Weight for bank angle loss
            pitch_weight: Weight for pitch angle loss
            smoothness_weight: Weight for smoothness regularization
            gradient_clip: Maximum gradient norm
            device: Device to train on ("auto", "cuda", "cpu")
            checkpoint_dir: Directory for saving checkpoints
            tensorboard_log: Directory for TensorBoard logs
        """
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.gradient_clip = gradient_clip
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard writer - create unique run directory
        if tensorboard_log:
            run_dir = _get_next_run_dir(tensorboard_log, prefix="BC")
            self.tensorboard_log = str(run_dir)
            self.writer = SummaryWriter(log_dir=self.tensorboard_log)
            print(f"TensorBoard logs: {self.tensorboard_log}")
        else:
            self.tensorboard_log = None
            self.writer = None

        # Loss function
        self.loss_fn = BCLoss(
            bank_weight=bank_weight,
            pitch_weight=pitch_weight,
            smoothness_weight=smoothness_weight,
        )

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=100,  # Will be updated in train()
            eta_min=lr * 0.01,
        )

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.train_history = []
        self.val_history = []

    def train(
        self,
        epochs: int = 100,
        early_stopping_patience: int = 10,
        log_interval: int = 100,
        save_every: int = 5,
    ) -> dict:
        """
        Run full training loop.

        Args:
            epochs: Number of training epochs
            early_stopping_patience: Stop if val loss doesn't improve
            log_interval: Print progress every N batches
            save_every: Save checkpoint every N epochs

        Returns:
            Dictionary with training history
        """
        # Update scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=epochs,
            eta_min=self.scheduler.eta_min,
        )

        patience_counter = 0
        start_time = time.time()

        print(f"Training on {self.device}")
        print(f"Train samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Val samples: {len(self.val_loader.dataset)}")

        for epoch in range(epochs):
            self.epoch = epoch

            # Train epoch
            train_metrics = self._train_epoch(log_interval)
            self.train_history.append(train_metrics)

            # Validation
            if self.val_loader:
                val_metrics = self._validate()
                self.val_history.append(val_metrics)

                # Early stopping check
                if val_metrics['total'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['total']
                    self._save_checkpoint('best_model.pt')
                    patience_counter = 0
                else:
                    patience_counter += 1

                print(
                    f"Epoch {epoch+1}/{epochs} | "
                    f"Train Loss: {train_metrics['total']:.4f} | "
                    f"Val Loss: {val_metrics['total']:.4f} | "
                    f"LR: {self.scheduler.get_last_lr()[0]:.2e}"
                )

                # Log to TensorBoard
                if self.writer:
                    self.writer.add_scalar('train/loss', train_metrics['total'], epoch)
                    self.writer.add_scalar('train/bank_loss', train_metrics.get('bank', 0), epoch)
                    self.writer.add_scalar('train/pitch_loss', train_metrics.get('pitch', 0), epoch)
                    self.writer.add_scalar('val/loss', val_metrics['total'], epoch)
                    self.writer.add_scalar('val/bank_loss', val_metrics.get('bank', 0), epoch)
                    self.writer.add_scalar('val/pitch_loss', val_metrics.get('pitch', 0), epoch)
                    self.writer.add_scalar('train/learning_rate', self.scheduler.get_last_lr()[0], epoch)

                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
            else:
                print(
                    f"Epoch {epoch+1}/{epochs} | "
                    f"Train Loss: {train_metrics['total']:.4f} | "
                    f"LR: {self.scheduler.get_last_lr()[0]:.2e}"
                )

                # Log to TensorBoard (no validation)
                if self.writer:
                    self.writer.add_scalar('train/loss', train_metrics['total'], epoch)
                    self.writer.add_scalar('train/bank_loss', train_metrics.get('bank', 0), epoch)
                    self.writer.add_scalar('train/pitch_loss', train_metrics.get('pitch', 0), epoch)
                    self.writer.add_scalar('train/learning_rate', self.scheduler.get_last_lr()[0], epoch)

            # Step scheduler
            self.scheduler.step()

            # Save periodic checkpoint
            if (epoch + 1) % save_every == 0:
                self._save_checkpoint(f'checkpoint_epoch_{epoch+1}.pt')

        # Save final model
        self._save_checkpoint('final_model.pt')

        total_time = time.time() - start_time
        print(f"\nTraining complete in {total_time/60:.1f} minutes")
        print(f"Best validation loss: {self.best_val_loss:.4f}")

        # Close TensorBoard writer
        if self.writer:
            self.writer.close()
            print(f"TensorBoard logs saved to: {self.tensorboard_log}")

        return {
            'train_history': self.train_history,
            'val_history': self.val_history,
            'best_val_loss': self.best_val_loss,
            'total_time': total_time,
        }

    def _train_epoch(self, log_interval: int) -> dict:
        """Train for one epoch."""
        self.model.train()
        tracker = MetricTracker()

        for batch_idx, (states, actions, thermal_mask) in enumerate(self.train_loader):
            states = states.to(self.device)
            actions = actions.to(self.device)
            thermal_mask = thermal_mask.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            pred_actions, _ = self.model(states)

            # Compute loss
            loss, loss_dict = self.loss_fn(pred_actions, actions)

            # Backward pass
            loss.backward()

            # Gradient clipping
            if self.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.gradient_clip
                )

            self.optimizer.step()

            # Track metrics
            tracker.update(loss_dict, count=states.shape[0])

            # Log progress
            if (batch_idx + 1) % log_interval == 0:
                print(
                    f"  Batch {batch_idx+1}/{len(self.train_loader)} | "
                    f"Loss: {loss_dict['total']:.4f}"
                )

        return tracker.get_all()

    def _validate(self) -> dict:
        """Run validation."""
        self.model.eval()
        tracker = MetricTracker()

        with torch.no_grad():
            for states, actions, thermal_mask in self.val_loader:
                states = states.to(self.device)
                actions = actions.to(self.device)

                pred_actions, _ = self.model(states)
                loss, loss_dict = self.loss_fn(pred_actions, actions)

                tracker.update(loss_dict, count=states.shape[0])

        return tracker.get_all()

    def evaluate(self, test_loader: DataLoader) -> ILMetrics:
        """
        Evaluate model on test set.

        Args:
            test_loader: DataLoader for test data

        Returns:
            ILMetrics with comprehensive evaluation
        """
        self.model.eval()

        all_preds = []
        all_targets = []

        with torch.no_grad():
            for states, actions, thermal_mask in test_loader:
                states = states.to(self.device)

                pred_actions, _ = self.model(states)

                all_preds.append(pred_actions.cpu().numpy())
                all_targets.append(actions.numpy())

        pred_actions = np.concatenate(all_preds, axis=0)
        target_actions = np.concatenate(all_targets, axis=0)

        return compute_il_metrics(pred_actions, target_actions)

    def _save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = self.checkpoint_dir / filename
        self.model.save(str(path))
        print(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path: str):
        """Load model from checkpoint."""
        self.model = self.model.__class__.load(path, map_location=str(self.device))
        self.model = self.model.to(self.device)
        print(f"Loaded checkpoint: {path}")
