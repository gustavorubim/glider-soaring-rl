import sys
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from run import ParentActorCB, mlp_actor_parameters  # noqa: E402


def test_full_anchor_restores_actor_after_last_update_while_critic_learns():
    env = gym.make("Pendulum-v1")
    try:
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=16,
            batch_size=16,
            n_epochs=1,
            learning_rate=0.002,
            seed=52,
            device="cpu",
        )
        before = [p.detach().clone() for p in mlp_actor_parameters(model.policy)]
        value = model.policy.value_net.weight.detach().clone()
        model.learn(total_timesteps=48, callback=ParentActorCB(1.0))
        assert model._n_updates == 3
        assert all(
            torch.equal(p, q)
            for p, q in zip(before, mlp_actor_parameters(model.policy), strict=True)
        )
        assert not torch.equal(value, model.policy.value_net.weight)
    finally:
        env.close()
