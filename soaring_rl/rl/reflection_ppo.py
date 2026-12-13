"""Optional PPO auxiliary updates using the aircraft's lateral reflection symmetry."""

import numpy as np
import torch
from stable_baselines3 import PPO

from soaring_rl.envs.reflection import permutation


class ReflectionPPO(PPO):
    def configure_reflection(self, frames, steps, weight):
        self.reflection_steps = steps
        self.reflection_weight = weight
        self.frame_width = self.observation_space.shape[0] // frames
        idx, sgn = permutation(self.frame_width, frames)
        self.reflect_index = torch.as_tensor(idx, device=self.device)
        self.reflect_sign = torch.as_tensor(sgn, device=self.device)

    def train(self):
        super().train()
        p = self.policy
        data = self.rollout_buffer.observations.reshape(-1, self.observation_space.shape[0])
        for _ in range(self.reflection_steps):
            obs = torch.as_tensor(
                data[np.random.randint(len(data), size=self.batch_size)], device=self.device
            )
            reflected = obs[:, self.reflect_index] * self.reflect_sign
            with torch.no_grad():
                target = p.get_distribution(obs).distribution.mean.clone()
                target[:, 0] *= -1
            predicted = p.get_distribution(reflected).distribution.mean
            # A neutral, wings-level pilot may legitimately choose either circling direction.
            # Impose bank symmetry only when already turning or tracking a clear bearing.
            frame = obs[:, -self.frame_width :]
            mask = (frame[:, 8].abs() > 0.22) | (frame[:, 0].abs() > 0.35)
            errors = torch.nn.functional.smooth_l1_loss(predicted, target, reduction="none")
            loss = self.reflection_weight * (errors[:, 1].mean() + (errors[:, 0] * mask).mean())
            p.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(p.parameters(), self.max_grad_norm)
            p.optimizer.step()
