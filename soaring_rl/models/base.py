"""
Base policy interface for soaring models.

Defines the common interface for all policy architectures.
"""

from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn as nn


class BasePolicy(nn.Module, ABC):
    """
    Abstract base class for soaring policies.

    All policy architectures should inherit from this class and implement
    the required methods.
    """

    def __init__(self, state_dim: int, action_dim: int):
        """
        Initialize base policy.

        Args:
            state_dim: Dimension of state/observation space
            action_dim: Dimension of action space
        """
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

    @abstractmethod
    def forward(
        self,
        states: torch.Tensor,
        hidden: Optional[tuple] = None
    ) -> tuple[torch.Tensor, Optional[tuple]]:
        """
        Forward pass through the policy.

        Args:
            states: Input states [batch, seq_len, state_dim] or [batch, state_dim]
            hidden: Optional hidden state for recurrent models

        Returns:
            Tuple of (actions, hidden_state):
            - actions: [batch, seq_len, action_dim] or [batch, action_dim]
            - hidden: Updated hidden state (or None for non-recurrent)
        """
        pass

    def get_action(
        self,
        state: torch.Tensor,
        hidden: Optional[tuple] = None,
        deterministic: bool = True
    ) -> tuple[torch.Tensor, Optional[tuple]]:
        """
        Get action for a single state (inference mode).

        Args:
            state: Single state [state_dim] or [1, state_dim]
            hidden: Hidden state from previous step
            deterministic: If True, return mean action; if False, sample

        Returns:
            Tuple of (action, hidden_state)
        """
        # Ensure proper shape
        if state.dim() == 1:
            state = state.unsqueeze(0).unsqueeze(0)  # [1, 1, state_dim]
        elif state.dim() == 2:
            state = state.unsqueeze(1)  # [batch, 1, state_dim]

        with torch.no_grad():
            actions, hidden = self.forward(state, hidden)

        # Return last action in sequence
        action = actions[:, -1, :]  # [batch, action_dim]

        return action, hidden

    def reset_hidden(self, batch_size: int = 1) -> Optional[tuple]:
        """
        Reset hidden state for a new episode.

        Override in recurrent models.

        Args:
            batch_size: Number of parallel environments

        Returns:
            Initial hidden state
        """
        return None

    def save(self, path: str):
        """Save model weights."""
        torch.save({
            'state_dict': self.state_dict(),
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
        }, path)

    @classmethod
    def load(cls, path: str, **kwargs):
        """Load model weights."""
        checkpoint = torch.load(path, map_location='cpu')
        model = cls(
            state_dim=checkpoint['state_dim'],
            action_dim=checkpoint['action_dim'],
            **kwargs
        )
        model.load_state_dict(checkpoint['state_dict'])
        return model
