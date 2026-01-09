"""
LSTM-based policy network for soaring.

Architecture:
- FC Encoder: state_dim -> hidden_dim
- LSTM: hidden_dim -> hidden_dim (multi-layer)
- FC Decoder: hidden_dim -> action_dim

Designed for both behavioral cloning and PPO fine-tuning.
"""

from typing import Optional

import torch
import torch.nn as nn

from .base import BasePolicy


class LSTMPolicy(BasePolicy):
    """
    LSTM-based policy for sequential decision making in soaring.

    Input: [batch, seq_len, state_dim]
    Output: [batch, seq_len, action_dim]

    The model processes sequences of states and outputs corresponding
    action predictions. Can be used autoregressively during inference.
    """

    def __init__(
        self,
        state_dim: int = 12,
        action_dim: int = 2,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ):
        """
        Initialize LSTM policy.

        Args:
            state_dim: Dimension of state/observation (default 12)
            action_dim: Dimension of action space (default 2: bank, pitch)
            hidden_size: LSTM hidden size (default 256)
            num_layers: Number of LSTM layers (default 2)
            dropout: Dropout probability (default 0.1)
            bidirectional: Use bidirectional LSTM (default False)
        """
        super().__init__(state_dim, action_dim)

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Encoder: state_dim -> encoder_dim
        encoder_dim = 128
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, encoder_dim),
            nn.LayerNorm(encoder_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=encoder_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )

        # Decoder: lstm_output -> action
        lstm_output_size = hidden_size * self.num_directions
        self.decoder = nn.Sequential(
            nn.Linear(lstm_output_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, action_dim),
            nn.Tanh(),  # Actions normalized to [-1, 1]
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize network weights."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'lstm' in name:
                    # Orthogonal initialization for LSTM
                    nn.init.orthogonal_(param)
                elif len(param.shape) >= 2:
                    # Xavier for linear layers
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def forward(
        self,
        states: torch.Tensor,
        hidden: Optional[tuple] = None
    ) -> tuple[torch.Tensor, tuple]:
        """
        Forward pass through the policy.

        Args:
            states: Input states [batch, seq_len, state_dim]
            hidden: Optional (h_0, c_0) tuple for LSTM

        Returns:
            Tuple of (actions, (h_n, c_n)):
            - actions: [batch, seq_len, action_dim]
            - hidden: Updated LSTM hidden state
        """
        batch_size = states.shape[0]

        # Initialize hidden state if not provided
        if hidden is None:
            hidden = self.reset_hidden(batch_size, states.device)

        # Encode states
        encoded = self.encoder(states)  # [batch, seq_len, encoder_dim]

        # Pass through LSTM
        lstm_out, hidden = self.lstm(encoded, hidden)  # [batch, seq_len, hidden*dirs]

        # Decode to actions
        actions = self.decoder(lstm_out)  # [batch, seq_len, action_dim]

        return actions, hidden

    def reset_hidden(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None
    ) -> tuple:
        """
        Reset LSTM hidden state.

        Args:
            batch_size: Number of parallel sequences
            device: Device for tensors

        Returns:
            Tuple of (h_0, c_0) tensors
        """
        if device is None:
            device = next(self.parameters()).device

        h_0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size,
            self.hidden_size,
            device=device
        )
        c_0 = torch.zeros(
            self.num_layers * self.num_directions,
            batch_size,
            self.hidden_size,
            device=device
        )
        return (h_0, c_0)

    def save(self, path: str):
        """Save model with architecture config."""
        torch.save({
            'state_dict': self.state_dict(),
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'bidirectional': self.bidirectional,
        }, path)

    @classmethod
    def load(cls, path: str, map_location: str = 'cpu') -> 'LSTMPolicy':
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=map_location)
        model = cls(
            state_dim=checkpoint['state_dim'],
            action_dim=checkpoint['action_dim'],
            hidden_size=checkpoint['hidden_size'],
            num_layers=checkpoint['num_layers'],
            bidirectional=checkpoint.get('bidirectional', False),
        )
        model.load_state_dict(checkpoint['state_dict'])
        return model


class LSTMPolicyWithValue(LSTMPolicy):
    """
    LSTM policy with value head for actor-critic methods (PPO).

    Extends LSTMPolicy with a value function estimate.
    """

    def __init__(
        self,
        state_dim: int = 12,
        action_dim: int = 2,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ):
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
        )

        # Value head (separate from actor)
        lstm_output_size = hidden_size * self.num_directions
        self.value_head = nn.Sequential(
            nn.Linear(lstm_output_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        states: torch.Tensor,
        hidden: Optional[tuple] = None
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """
        Forward pass returning actions and values.

        Args:
            states: Input states [batch, seq_len, state_dim]
            hidden: Optional LSTM hidden state

        Returns:
            Tuple of (actions, values, hidden):
            - actions: [batch, seq_len, action_dim]
            - values: [batch, seq_len, 1]
            - hidden: Updated LSTM hidden state
        """
        batch_size = states.shape[0]

        if hidden is None:
            hidden = self.reset_hidden(batch_size, states.device)

        # Encode states
        encoded = self.encoder(states)

        # Pass through LSTM
        lstm_out, hidden = self.lstm(encoded, hidden)

        # Actor output
        actions = self.decoder(lstm_out)

        # Critic output
        values = self.value_head(lstm_out)

        return actions, values, hidden

    def get_action_and_value(
        self,
        states: torch.Tensor,
        hidden: Optional[tuple] = None
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        """
        Get action and value for PPO rollout.

        Args:
            states: [batch, seq_len, state_dim] or [batch, state_dim]
            hidden: LSTM hidden state

        Returns:
            (actions, values, hidden)
        """
        if states.dim() == 2:
            states = states.unsqueeze(1)  # Add seq dimension

        actions, values, hidden = self.forward(states, hidden)

        # Return last timestep for single-step inference
        if states.shape[1] == 1:
            actions = actions.squeeze(1)
            values = values.squeeze(1)

        return actions, values, hidden
