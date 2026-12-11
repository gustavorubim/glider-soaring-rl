"""Run PPO training until a shared wall-clock deadline; log (time, timesteps) at each rollout start."""
import argparse
import json
import os
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True); p.add_argument("--n-envs", type=int, required=True)
    p.add_argument("--device", default="cuda"); p.add_argument("--torch-threads", type=int, default=0)
    p.add_argument("--stop-at", type=float, required=True); p.add_argument("--out", required=True)
    p.add_argument("--ckpt", required=True)
    a = p.parse_args()
    os.chdir(a.repo)
    import torch
    if a.torch_threads: torch.set_num_threads(a.torch_threads)
    from stable_baselines3.common.callbacks import BaseCallback

    from soaring_rl.envs import SoaringEnv
    from soaring_rl.rl import PPOTrainer
    log = open(a.out, "w")
    def rec(kind, steps):
        log.write(json.dumps({"t": time.time(), "steps": int(steps), "kind": kind, "dev": a.device, "n_envs": a.n_envs}) + "\n"); log.flush()

    class CB(BaseCallback):
        def _on_rollout_start(self): rec("rs", self.num_timesteps)
        def _on_step(self): return time.time() < a.stop_at

    trainer = PPOTrainer(
        env=SoaringEnv(task_distance_km=50.0, thermal_density=0.3, wind_speed=5.0, reward_mode="energy"),
        bc_checkpoint="checkpoints/bc/best_model.pt", encoder_dropout=0.0,
        n_steps=2048, batch_size=256, n_epochs=5, n_envs=a.n_envs, device=a.device,
        tensorboard_log=None, checkpoint_dir=a.ckpt, normalizer_path="checkpoints/bc/normalizer.npz",
        seed=42, verbose=0, use_subproc=True)
    rec("ready", 0)
    trainer.model.learn(total_timesteps=10**9, callback=CB(), progress_bar=False)
    trainer.env.close()

if __name__ == "__main__":
    sys.exit(main())
