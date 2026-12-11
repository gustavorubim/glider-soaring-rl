"""
PPO trainer with imitation learning initialization.

Uses sb3-contrib RecurrentPPO with LSTM policy,
initialized from behavioral cloning checkpoint.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces

from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3_contrib.ppo_recurrent.ppo_recurrent import RecurrentRolloutBuffer
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from ..models.lstm_policy import LSTMPolicy
from ..envs import SoaringEnv, CurriculumSoaringEnv, NormalizedObservationWrapper, load_normalizer
from .curriculum import CurriculumManager


class VerboseRecurrentPPO(RecurrentPPO):
    """
    RecurrentPPO with verbose logging during optimization epochs.

    Shows progress during the train() phase which otherwise has no output.
    """

    def __init__(self, *args, verbose_level: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.verbose_level = verbose_level
        self._epoch_start_time = None
        self._update_start_time = None

    def train(self) -> None:
        """Override train to add epoch-level logging."""
        if self.verbose_level < 2:
            # Normal training without extra logging
            return super().train()

        self._update_start_time = time.time()

        # Calculate expected iterations
        buffer_size = self.rollout_buffer.buffer_size
        batch_size = self.batch_size
        n_epochs = self.n_epochs
        total_minibatches = (buffer_size // batch_size) * n_epochs if batch_size else 0

        # We need to replicate the parent's train() logic but add logging
        # This is adapted from sb3-contrib RecurrentPPO.train()

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)
        else:
            clip_range_vf = None

        entropy_losses = []
        pg_losses = []
        value_losses = []
        clip_fractions = []

        continue_training = True
        minibatch_count = 0

        for epoch in range(self.n_epochs):
            epoch_start = time.time()
            approx_kl_divs = []
            epoch_minibatches = 0

            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations,
                    actions,
                    rollout_data.lstm_states,
                    rollout_data.episode_starts,
                )

                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = torch.exp(log_prob - rollout_data.old_log_prob)

                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -torch.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = torch.mean((torch.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )

                value_loss = torch.nn.functional.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -torch.mean(-log_prob)
                else:
                    entropy_loss = -torch.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

                approx_kl_divs.append(torch.mean(rollout_data.old_log_prob - log_prob).detach().cpu().numpy())
                minibatch_count += 1
                epoch_minibatches += 1

            epoch_elapsed = time.time() - epoch_start
            avg_kl = np.mean(approx_kl_divs)

            print(f"    Epoch {epoch + 1}/{self.n_epochs} complete | "
                  f"{epoch_minibatches} batches | "
                  f"{epoch_elapsed:.1f}s | "
                  f"KL: {avg_kl:.4f} | "
                  f"Loss: {np.mean(pg_losses[-epoch_minibatches:]):.3f}", flush=True)

            self._n_updates += 1

            if self.target_kl is not None and avg_kl > 1.5 * self.target_kl:
                print(f"    Early stopping at epoch {epoch + 1} due to reaching max KL: {avg_kl:.4f}", flush=True)
                continue_training = False
                break

        total_elapsed = time.time() - self._update_start_time
        print(f"  Update complete: {minibatch_count} minibatches in {total_elapsed:.1f}s "
              f"({minibatch_count/total_elapsed:.0f} batches/s)", flush=True)

        # Log to tensorboard
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


class EncoderExtractor(BaseFeaturesExtractor):
    """
    Encoder-only feature extractor that matches BC encoder.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        features_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__(observation_space, features_dim)

        input_dim = observation_space.shape[0]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.encoder(observations)


class PPOTrainer:
    """
    PPO trainer with imitation learning initialization.

    Features:
    - Load pretrained BC weights into actor network
    - Curriculum learning support
    - Automatic checkpointing and logging

    Usage:
        trainer = PPOTrainer(
            env=SoaringEnv(),
            bc_checkpoint='checkpoints/bc/best_model.pt',
        )
        trainer.train(total_timesteps=1_000_000)
    """

    def __init__(
        self,
        env: Union[SoaringEnv, VecEnv],
        bc_checkpoint: Optional[str] = None,
        hidden_size: int = 256,
        num_layers: int = 2,
        encoder_dim: int = 128,
        encoder_dropout: float = 0.1,
        learning_rate: float = 3e-5,
        n_steps: int = 8192,
        batch_size: int = 128,
        n_epochs: int = 5,
        gamma: float = 0.995,
        clip_range: float = 0.1,
        ent_coef: float = 0.005,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        n_envs: int = 16,
        device: str = "auto",
        tensorboard_log: str = "tensorboard_logs/ppo",
        checkpoint_dir: str = "checkpoints/ppo",
        normalizer_path: Optional[str] = None,
        curriculum: Optional[CurriculumManager] = None,
        seed: Optional[int] = None,
        verbose: int = 1,
        use_subproc: bool = True,
    ):
        """
        Initialize PPO trainer.

        Args:
            env: Training environment (will be vectorized if not already)
            bc_checkpoint: Path to BC model checkpoint for initialization
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            encoder_dim: Encoder output size (matches BC encoder)
            encoder_dropout: Dropout probability for encoder/LSTM
            learning_rate: Learning rate (lower for fine-tuning)
            n_steps: Steps per environment per update
            batch_size: Minibatch size
            n_epochs: Number of epochs per update
            gamma: Discount factor
            clip_range: PPO clip range
            ent_coef: Entropy coefficient
            vf_coef: Value function coefficient
            max_grad_norm: Maximum gradient norm
            n_envs: Number of parallel environments
            device: Device for training
            tensorboard_log: TensorBoard log directory
            checkpoint_dir: Checkpoint save directory
            normalizer_path: Path to IL normalizer (.npz) for observation scaling
            curriculum: CurriculumManager for auto-advancing difficulty
            seed: Random seed
            verbose: Verbosity level (0=minimal, 1=normal, 2=detailed with epoch info)
            use_subproc: Use SubprocVecEnv (multiprocessing) for parallel env stepping.
                         Default True since LSTM policies benefit from overlapping
                         env stepping with GPU inference.
        """
        self.verbose = verbose
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.encoder_dim = encoder_dim
        self.encoder_dropout = encoder_dropout
        self.bc_checkpoint = bc_checkpoint
        self.normalizer_path = normalizer_path
        self.normalizer = load_normalizer(normalizer_path) if normalizer_path else None
        self.curriculum = curriculum
        self.use_subproc = use_subproc
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Create vectorized environment
        if isinstance(env, VecEnv):
            self.env = env
        else:
            self.env = self._make_vec_env(env, n_envs, seed)

        # Create recurrent PPO model (use verbose version for detailed logging)
        ppo_class = VerboseRecurrentPPO if verbose >= 2 else RecurrentPPO
        ppo_kwargs = {
            "policy": RecurrentActorCriticPolicy,
            "env": self.env,
            "learning_rate": learning_rate,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "n_epochs": n_epochs,
            "gamma": gamma,
            "clip_range": clip_range,
            "ent_coef": ent_coef,
            "vf_coef": vf_coef,
            "max_grad_norm": max_grad_norm,
            "tensorboard_log": tensorboard_log,
            "device": device,
            "seed": seed,
            "verbose": verbose,
            "policy_kwargs": {
                "features_extractor_class": EncoderExtractor,
                "features_extractor_kwargs": {
                    "features_dim": encoder_dim,
                    "dropout": encoder_dropout,
                },
                "activation_fn": nn.ReLU,
                "lstm_hidden_size": hidden_size,
                "n_lstm_layers": num_layers,
                "shared_lstm": True,
                "enable_critic_lstm": False,
                "lstm_kwargs": {"dropout": encoder_dropout},
            },
        }
        if verbose >= 2:
            ppo_kwargs["verbose_level"] = verbose
        self.model = ppo_class(**ppo_kwargs)

        # Load BC weights if provided
        if bc_checkpoint:
            self._load_bc_weights(bc_checkpoint)

    def _make_vec_env(
        self,
        env: SoaringEnv,
        n_envs: int,
        seed: Optional[int],
    ) -> VecEnv:
        """Create vectorized environment."""
        def make_env(rank: int):
            def _init():
                e = SoaringEnv(
                    task_distance_km=env.task_distance_km,
                    thermal_density=env.thermal_density,
                    wind_speed=env.wind_speed,
                    dt=env.dt,
                    max_time=env.max_time,
                    reward_mode=env.reward_mode,
                )
                e.reset(seed=seed + rank if seed is not None else None)
                if self.normalizer is not None:
                    e = NormalizedObservationWrapper(e, self.normalizer)
                return e
            return _init

        if n_envs == 1 or not self.use_subproc:
            # DummyVecEnv is faster for optimized envs (no IPC overhead)
            return DummyVecEnv([make_env(i) for i in range(n_envs)])
        else:
            # SubprocVecEnv for slow envs where parallelism helps
            return SubprocVecEnv([make_env(i) for i in range(n_envs)])

    def _load_bc_weights(self, checkpoint_path: str):
        """
        Load BC checkpoint weights into PPO policy encoder/LSTM.

        Maps BC encoder and LSTM weights into the recurrent policy.
        """
        print(f"Loading BC weights from: {checkpoint_path}")

        # Load BC model
        bc_model = LSTMPolicy.load(checkpoint_path, map_location=self.model.device)
        bc_state = bc_model.state_dict()

        # Get PPO policy state dict
        ppo_policy = self.model.policy
        ppo_state = ppo_policy.state_dict()

        # Encoder mapping
        weight_mapping = {
            'encoder.0.weight': 'features_extractor.encoder.0.weight',
            'encoder.0.bias': 'features_extractor.encoder.0.bias',
            'encoder.1.weight': 'features_extractor.encoder.1.weight',
            'encoder.1.bias': 'features_extractor.encoder.1.bias',
        }

        # Detect LSTM prefix in policy state dict
        lstm_prefix = None
        for candidate in ("lstm", "lstm_actor"):
            if any(k.startswith(candidate + ".") for k in ppo_state.keys()):
                lstm_prefix = candidate
                break

        if lstm_prefix:
            for layer in range(self.num_layers):
                for suffix in ("weight_ih_l", "weight_hh_l", "bias_ih_l", "bias_hh_l"):
                    bc_key = f"lstm.{suffix}{layer}"
                    ppo_key = f"{lstm_prefix}.{suffix}{layer}"
                    weight_mapping[bc_key] = ppo_key
        else:
            print("  Warning: No LSTM weights found in PPO policy; skipping LSTM init.")

        loaded_count = 0
        for bc_key, ppo_key in weight_mapping.items():
            if bc_key in bc_state and ppo_key in ppo_state:
                bc_tensor = bc_state[bc_key]
                ppo_tensor = ppo_state[ppo_key]

                if bc_tensor.shape == ppo_tensor.shape:
                    ppo_state[ppo_key] = bc_tensor
                    loaded_count += 1
                elif bc_key == 'encoder.0.weight' and len(bc_tensor.shape) == 2:
                    # Handle 12D BC -> 13D PPO encoder input dimension mismatch
                    # Pad BC weights with zeros for the extra input dimension
                    bc_out, bc_in = bc_tensor.shape
                    ppo_out, ppo_in = ppo_tensor.shape
                    if bc_out == ppo_out and ppo_in > bc_in:
                        # Pad with zeros for new input dimensions
                        extra_dims = ppo_in - bc_in
                        padding = torch.zeros(bc_out, extra_dims, device=bc_tensor.device, dtype=bc_tensor.dtype)
                        padded_weights = torch.cat([bc_tensor, padding], dim=1)
                        ppo_state[ppo_key] = padded_weights
                        loaded_count += 1
                        print(f"  Padded {bc_key}: {bc_tensor.shape} -> {padded_weights.shape} (added {extra_dims} input dims)")
                    else:
                        print(f"  Shape mismatch for {bc_key}: "
                              f"{bc_tensor.shape} vs {ppo_tensor.shape}")
                else:
                    print(f"  Shape mismatch for {bc_key}: "
                          f"{bc_tensor.shape} vs {ppo_tensor.shape}")

        # Load updated state dict
        ppo_policy.load_state_dict(ppo_state)
        print(f"  Loaded {loaded_count}/{len(weight_mapping)} weight tensors")

    def train(
        self,
        total_timesteps: int = 1_000_000,
        eval_freq: int = 10_000,
        n_eval_episodes: int = 10,
        save_freq: int = 50_000,
        log_interval: int = 1,
        reset_num_timesteps: bool = True,
        progress_bar: bool = True,
    ) -> Dict[str, Any]:
        """
        Train PPO model.

        Args:
            total_timesteps: Total training timesteps
            eval_freq: Evaluation frequency
            n_eval_episodes: Number of evaluation episodes
            save_freq: Checkpoint save frequency
            log_interval: Logging interval
            reset_num_timesteps: Reset timestep counter
            progress_bar: Show progress bar

        Returns:
            Training statistics
        """
        # Create evaluation environment
        def _make_eval_env():
            e = SoaringEnv(
                task_distance_km=self.env.get_attr('task_distance_km')[0],
                thermal_density=self.env.get_attr('thermal_density')[0],
                wind_speed=self.env.get_attr('wind_speed')[0],
                max_time=self.env.get_attr('max_time')[0],
                reward_mode=self.env.get_attr('reward_mode')[0],
            )
            if self.normalizer is not None:
                e = NormalizedObservationWrapper(e, self.normalizer)
            return e

        eval_env = DummyVecEnv([_make_eval_env])

        # Callbacks
        callbacks = [
            RewardLoggingCallback(log_freq=2000, verbose=self.verbose),
        ]

        # Add update progress callback for verbose=2
        if self.verbose >= 2:
            callbacks.append(UpdateProgressCallback(
                n_steps=self.model.n_steps,
                n_envs=self.env.num_envs,
                n_epochs=self.model.n_epochs,
                batch_size=self.model.batch_size,
            ))

        callbacks.extend([
            EvalCallback(
                eval_env,
                best_model_save_path=str(self.checkpoint_dir),
                log_path=str(self.checkpoint_dir / "eval_logs"),
                eval_freq=eval_freq,
                n_eval_episodes=n_eval_episodes,
                deterministic=True,
            ),
            CheckpointCallback(
                save_freq=save_freq,
                save_path=str(self.checkpoint_dir),
                name_prefix="ppo_soaring",
            ),
        ])

        # Add curriculum callback if provided
        if self.curriculum is not None:
            callbacks.append(CurriculumCallback(
                curriculum=self.curriculum,
                check_freq=20,  # Check every 20 episodes
                eval_env=eval_env,
            ))

        # Train
        print(f"\nStarting PPO training for {total_timesteps:,} timesteps...")
        print(f"  Device: {self.model.device}")
        print(f"  Environments: {self.env.num_envs}")
        print(f"  Checkpoint dir: {self.checkpoint_dir}")

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            log_interval=log_interval,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

        # Save final model
        final_path = self.checkpoint_dir / "final_model"
        self.model.save(str(final_path))
        print(f"\nSaved final model to: {final_path}")

        # Save training info
        info = {
            'total_timesteps': total_timesteps,
            'bc_checkpoint': self.bc_checkpoint,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'encoder_dim': self.encoder_dim,
            'normalizer_path': self.normalizer_path,
        }
        with open(self.checkpoint_dir / "training_info.json", 'w') as f:
            json.dump(info, f, indent=2)

        return info

    def evaluate(
        self,
        n_episodes: int = 100,
        deterministic: bool = True,
    ) -> Dict[str, float]:
        """
        Evaluate trained model.

        Args:
            n_episodes: Number of evaluation episodes
            deterministic: Use deterministic actions

        Returns:
            Evaluation metrics
        """
        # Evaluate on the training env's current config (curriculum level), not a fixed task
        eval_env = SoaringEnv(
            task_distance_km=self.env.get_attr('task_distance_km')[0],
            thermal_density=self.env.get_attr('thermal_density')[0],
            wind_speed=self.env.get_attr('wind_speed')[0],
            max_time=self.env.get_attr('max_time')[0],
            reward_mode=self.env.get_attr('reward_mode')[0],
        )
        if self.normalizer is not None:
            eval_env = NormalizedObservationWrapper(eval_env, self.normalizer)

        episode_rewards = []
        episode_lengths = []
        task_completions = 0
        total_distances = []

        for ep in range(n_episodes):
            obs, info = eval_env.reset()
            done = False
            episode_reward = 0
            episode_length = 0
            state = None
            episode_start = np.ones((1,), dtype=bool)

            while not done:
                action, state = self.model.predict(
                    obs,
                    state=state,
                    episode_start=episode_start,
                    deterministic=deterministic,
                )
                obs, reward, terminated, truncated, info = eval_env.step(action)
                done = terminated or truncated
                episode_reward += reward
                episode_length += 1
                episode_start = np.array([done], dtype=bool)

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)

            if info.get('task_finished', False):
                task_completions += 1

            total_dist = info.get('task_distance', 0.0)
            progress = 1.0 - info.get('distance_to_go', total_dist) / total_dist if total_dist > 0 else 0.0
            total_distances.append(progress)

        metrics = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'completion_rate': task_completions / n_episodes,
            'mean_progress': np.mean(total_distances),
        }

        print("\nEvaluation Results:")
        print(f"  Mean reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
        print(f"  Mean length: {metrics['mean_length']:.0f} steps")
        print(f"  Completion rate: {metrics['completion_rate']*100:.1f}%")
        print(f"  Mean progress: {metrics['mean_progress']*100:.1f}%")

        return metrics

    def load(self, path: str):
        """Load model from checkpoint."""
        self.model = RecurrentPPO.load(path, env=self.env)
        print(f"Loaded model from: {path}")

    def save(self, path: str):
        """Save model to checkpoint."""
        self.model.save(path)
        print(f"Saved model to: {path}")


class CheckpointCallback(BaseCallback):
    """Callback for saving checkpoints during training."""

    def __init__(
        self,
        save_freq: int,
        save_path: str,
        name_prefix: str = "model",
    ):
        super().__init__()
        self.save_freq = save_freq
        self.save_path = Path(save_path)
        self.name_prefix = name_prefix

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = self.save_path / f"{self.name_prefix}_{self.num_timesteps}_steps"
            self.model.save(str(path))
        return True


class UpdateProgressCallback(BaseCallback):
    """
    Callback for showing detailed progress during PPO updates.

    Shows iteration number, rollout collection progress, and update epoch info.
    """

    def __init__(
        self,
        n_steps: int,
        n_envs: int,
        n_epochs: int,
        batch_size: int,
    ):
        super().__init__(verbose=0)
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.rollout_buffer_size = n_steps * n_envs
        self.n_minibatches = self.rollout_buffer_size // batch_size
        self.iteration = 0
        self.steps_in_rollout = 0
        self.rollout_start_time = None
        import time
        self.time = time

    def _on_training_start(self):
        """Show training configuration."""
        print(f"\n[Detailed Mode] Training started", flush=True)
        print(f"  Rollout size: {self.rollout_buffer_size:,} ({self.n_steps} steps x {self.n_envs} envs)", flush=True)
        print(f"  Minibatches per epoch: {self.n_minibatches}", flush=True)
        print(f"  Total minibatches per update: {self.n_minibatches * self.n_epochs}", flush=True)
        self.rollout_start_time = self.time.time()

    def _on_step(self) -> bool:
        self.steps_in_rollout += self.n_envs

        # Show progress every 10% of rollout
        progress = self.steps_in_rollout / self.rollout_buffer_size
        if self.steps_in_rollout % (self.rollout_buffer_size // 10) < self.n_envs:
            elapsed = self.time.time() - self.rollout_start_time if self.rollout_start_time else 0
            fps = self.steps_in_rollout / elapsed if elapsed > 0 else 0
            print(f"    Rollout: {progress*100:.0f}% ({self.steps_in_rollout:,}/{self.rollout_buffer_size:,}) | FPS: {fps:.0f}", flush=True)

        return True

    def _on_rollout_end(self):
        """Called when rollout is complete, before updates begin."""
        elapsed = self.time.time() - self.rollout_start_time if self.rollout_start_time else 0
        fps = self.rollout_buffer_size / elapsed if elapsed > 0 else 0
        print(f"\n  [Iter {self.iteration + 1}] Rollout complete ({elapsed:.1f}s, {fps:.0f} FPS)", flush=True)
        print(f"  Starting {self.n_epochs} epochs of updates ({self.n_minibatches * self.n_epochs} minibatches)...", flush=True)

        # Reset for next rollout
        self.iteration += 1
        self.steps_in_rollout = 0
        self.rollout_start_time = self.time.time()

    def _on_training_end(self):
        """Show final summary."""
        print(f"\n[Detailed Mode] Training completed after {self.iteration} iterations", flush=True)


class RewardLoggingCallback(BaseCallback):
    """Callback for logging rewards during training to TensorBoard and console."""

    def __init__(self, log_freq: int = 1000, verbose: int = 1):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.verbosity = verbose  # Store our custom verbose level
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_rewards = None
        self.current_lengths = None

    def _on_training_start(self):
        """Initialize tracking arrays for each environment."""
        n_envs = self.training_env.num_envs
        self.current_rewards = np.zeros(n_envs)
        self.current_lengths = np.zeros(n_envs)

    def _on_step(self) -> bool:
        # Accumulate rewards
        if self.current_rewards is not None:
            self.current_rewards += self.locals['rewards']
            self.current_lengths += 1

            # Check for episode endings
            dones = self.locals['dones']
            for i, done in enumerate(dones):
                if done:
                    self.episode_rewards.append(self.current_rewards[i])
                    self.episode_lengths.append(self.current_lengths[i])
                    self.current_rewards[i] = 0
                    self.current_lengths[i] = 0

        # Log every log_freq steps
        if self.num_timesteps % self.log_freq == 0 and len(self.episode_rewards) > 0:
            recent_rewards = self.episode_rewards[-100:]  # Last 100 episodes
            recent_lengths = self.episode_lengths[-100:]

            mean_reward = np.mean(recent_rewards)
            std_reward = np.std(recent_rewards)
            mean_length = np.mean(recent_lengths)
            min_reward = np.min(recent_rewards)
            max_reward = np.max(recent_rewards)

            # Log to TensorBoard
            self.logger.record("train/mean_reward", mean_reward)
            self.logger.record("train/std_reward", std_reward)
            self.logger.record("train/min_reward", min_reward)
            self.logger.record("train/max_reward", max_reward)
            self.logger.record("train/mean_episode_length", mean_length)
            self.logger.record("train/total_episodes", len(self.episode_rewards))

            # Console output
            if self.verbosity >= 1:
                print(f"  Timestep {self.num_timesteps:,} | "
                      f"Episodes: {len(self.episode_rewards)} | "
                      f"Reward: {mean_reward:.1f} ± {std_reward:.1f} | "
                      f"Length: {mean_length:.0f}", flush=True)

        return True

    def _on_training_end(self):
        """Print final statistics."""
        if len(self.episode_rewards) > 0:
            print(f"\nTraining Summary:")
            print(f"  Total episodes: {len(self.episode_rewards)}")
            print(f"  Mean reward: {np.mean(self.episode_rewards):.2f}")
            print(f"  Max reward: {np.max(self.episode_rewards):.2f}")
            print(f"  Mean length: {np.mean(self.episode_lengths):.0f}")


class CurriculumCallback(BaseCallback):
    """
    Callback for curriculum learning with automatic level advancement.

    Tracks episode outcomes and advances difficulty when success criteria are met.
    Logs curriculum progress to TensorBoard.
    """

    def __init__(
        self,
        curriculum: CurriculumManager,
        check_freq: int = 10,
        eval_env: Optional[VecEnv] = None,
        log_freq: int = 1000,
        verbose: int = 1,
    ):
        """
        Initialize curriculum callback.

        Args:
            curriculum: CurriculumManager instance
            check_freq: How often to check for advancement (in episodes)
            eval_env: Evaluation environment to update on level change
            log_freq: How often to log curriculum stats to TensorBoard (in timesteps)
            verbose: Verbosity level
        """
        super().__init__(verbose)
        self.curriculum = curriculum
        self.check_freq = check_freq
        self.eval_env = eval_env
        self.log_freq = log_freq
        self.current_rewards = None
        self.episode_count = 0
        self.level_names = {level.name: idx for idx, level in enumerate(curriculum.levels)}

    def _on_training_start(self):
        """Initialize tracking and log initial curriculum state."""
        n_envs = self.training_env.num_envs
        self.current_rewards = np.zeros(n_envs)
        print(f"\nCurriculum: Starting at level '{self.curriculum.current_level.name}'")
        print(f"  Task distance: {self.curriculum.current_level.task_distance_km} km")
        print(f"  Thermal density: {self.curriculum.current_level.thermal_density}")
        print(f"  Wind speed: {self.curriculum.current_level.wind_speed} m/s")

        # Log initial curriculum state to TensorBoard
        self._log_curriculum_stats()

    def _on_step(self) -> bool:
        # Accumulate rewards
        if self.current_rewards is not None:
            self.current_rewards += self.locals['rewards']

            # Check for episode endings
            dones = self.locals['dones']
            infos = self.locals.get('infos', [{}] * len(dones))

            for i, done in enumerate(dones):
                if done:
                    info = infos[i] if i < len(infos) else {}
                    # Determine success (task completed or good progress)
                    task_finished = info.get('task_finished', False)
                    current_wp = info.get('current_waypoint', '')
                    success = task_finished or current_wp == 'Finish'

                    self.curriculum.record_episode(
                        success=success,
                        reward=self.current_rewards[i],
                        info=info,
                    )
                    self.current_rewards[i] = 0
                    self.episode_count += 1

                    # Check for advancement periodically
                    if self.episode_count % self.check_freq == 0:
                        if self.curriculum.should_advance():
                            if self.curriculum.advance_level():
                                config = self.curriculum.get_env_config()
                                self._update_envs(config)
                                # Log level change to TensorBoard
                                self._log_curriculum_stats()

        # Log curriculum stats periodically
        if self.num_timesteps % self.log_freq == 0:
            self._log_curriculum_stats()

        return True

    def _log_curriculum_stats(self):
        """Log curriculum statistics to TensorBoard."""
        stats = self.curriculum.get_stats()
        level = self.curriculum.current_level

        # Log curriculum level as a numeric index (0=easy, 1=medium, 2=hard, 3=expert)
        self.logger.record("curriculum/level_idx", stats['level_idx'])
        self.logger.record("curriculum/level_episodes", stats['level_episodes'])
        self.logger.record("curriculum/success_rate", stats['success_rate'])
        self.logger.record("curriculum/total_episodes", stats['total_episodes'])

        # Log current level configuration
        self.logger.record("curriculum/task_distance_km", level.task_distance_km)
        self.logger.record("curriculum/thermal_density", level.thermal_density)
        self.logger.record("curriculum/wind_speed", level.wind_speed)

        # Log progress toward advancement
        episodes_needed = max(0, level.min_episodes - stats['level_episodes'])
        success_gap = max(0, level.success_threshold - stats['success_rate'])
        self.logger.record("curriculum/episodes_until_eligible", episodes_needed)
        self.logger.record("curriculum/success_gap", success_gap)

    def _on_training_end(self):
        """Print curriculum statistics."""
        stats = self.curriculum.get_stats()
        print(f"\nCurriculum Summary:")
        print(f"  Final level: {stats['current_level']}")
        print(f"  Total episodes: {stats['total_episodes']}")
        print(f"  Level episodes: {stats['level_episodes']}")
        print(f"  Success rate: {stats['success_rate']*100:.1f}%")

    def _update_envs(self, config: Dict[str, float]) -> None:
        if self.training_env is not None:
            self.training_env.env_method("set_task_config", **config)
        if self.eval_env is not None:
            self.eval_env.env_method("set_task_config", **config)
