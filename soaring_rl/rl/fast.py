"""Faster Stable-Baselines3 building blocks. Both keep the stock interface and checkpoint format."""

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


class FastVecEnv(DummyVecEnv):
    """DummyVecEnv that copies each step's info dict instead of deep-copying everything in it.

    SoaringEnv builds a new info dict every step, so nothing in it changes after it is returned.
    """

    def step_wait(self):
        for i, env in enumerate(self.envs):
            obs, self.buf_rews[i], terminated, truncated, info = env.step(self.actions[i])
            self.buf_dones[i] = terminated or truncated
            info["TimeLimit.truncated"] = truncated and not terminated
            if self.buf_dones[i]:
                info["terminal_observation"] = obs
                obs, self.reset_infos[i] = env.reset()
            self.buf_infos[i] = info
            self._save_obs(i, obs)
        infos = [info.copy() for info in self.buf_infos]
        return self._obs_from_buf(), self.buf_rews.copy(), self.buf_dones.copy(), infos


def update_device(choice="auto"):
    """Resolve auto to cuda when a GPU is available, otherwise cpu."""
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return choice


class FastPPO(PPO):
    """PPO that flies on the CPU and runs its gradient updates on ``update_on``.

    The policy itself moves for each update and returns afterwards, so callbacks, frozen
    parameters and saved checkpoints behave as in PPO. Load checkpoints with plain ``PPO.load``.
    """

    update_on = "cpu"

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "update_on"]

    def _move(self, device):
        self.policy.to(device)
        for state in self.policy.optimizer.state.values():
            for key, value in state.items():
                # Adam keeps its step counter on the CPU.
                if torch.is_tensor(value) and key != "step":
                    state[key] = value.to(device)

    def train(self):
        if self.update_on == "cpu":
            return super().train()
        home = self.rollout_buffer.device
        self._move(self.update_on)
        self.rollout_buffer.device = torch.device(self.update_on)
        try:
            super().train()
        finally:
            self.rollout_buffer.device = home
            self._move(home)
