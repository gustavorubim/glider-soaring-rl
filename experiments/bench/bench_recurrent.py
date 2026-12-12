"""Throughput benchmark for soaring_rl PPO training (rollout vs update, no eval)."""
import argparse
import json
import os
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--n-envs", type=int, required=True)
    p.add_argument("--n-steps", type=int, default=2048)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dummy", action="store_true")
    p.add_argument("--torch-threads", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", required=True)
    a = p.parse_args()

    os.chdir(a.repo)
    import torch
    if a.torch_threads:
        torch.set_num_threads(a.torch_threads)
    from stable_baselines3.common.callbacks import BaseCallback

    from soaring_rl.envs import SoaringEnv
    from soaring_rl.rl import PPOTrainer

    class Timing(BaseCallback):
        def __init__(self):
            super().__init__()
            self.starts, self.ends = [], []

        def _on_rollout_start(self):
            self.starts.append(time.perf_counter())

        def _on_rollout_end(self):
            self.ends.append(time.perf_counter())

        def _on_step(self):
            return True

    t0 = time.perf_counter()
    trainer = PPOTrainer(
        env=SoaringEnv(task_distance_km=50.0, thermal_density=0.3, wind_speed=5.0,
                       reward_mode="energy"),
        bc_checkpoint="checkpoints/bc/best_model.pt",
        encoder_dropout=0.0,
        n_steps=a.n_steps, batch_size=a.batch_size, n_epochs=5,
        n_envs=a.n_envs, device=a.device, tensorboard_log=None,
        checkpoint_dir=a.ckpt, normalizer_path="checkpoints/bc/normalizer.npz",
        seed=42, verbose=0, use_subproc=not a.dummy,
    )
    setup_s = time.perf_counter() - t0
    cb = Timing()
    per_iter = a.n_envs * a.n_steps
    trainer.model.learn(total_timesteps=a.iters * per_iter, callback=cb, progress_bar=False)
    t_end = time.perf_counter()
    trainer.env.close()

    roll = [e - s for s, e in zip(cb.starts, cb.ends)]
    upd = [cb.starts[i + 1] - cb.ends[i] for i in range(len(cb.ends) - 1)] + [t_end - cb.ends[-1]]
    # steady state: drop first iteration (JIT / worker warm-up)
    r, u = roll[1:], upd[1:]
    n = len(r)
    res = {
        "tag": a.tag, "n_envs": a.n_envs, "n_steps": a.n_steps, "device": a.device,
        "vec": "dummy" if a.dummy else "subproc", "batch": a.batch_size,
        "setup_s": round(setup_s, 1),
        "rollout_fps": round(n * per_iter / sum(r)),
        "update_sps": round(n * per_iter / sum(u)),
        "total_fps": round(n * per_iter / (sum(r) + sum(u))),
        "rollout_frac": round(sum(r) / (sum(r) + sum(u)), 2),
        "first_rollout_fps": round(per_iter / roll[0]),
        "steady_t0": time.time() - (t_end - cb.starts[1]), "steady_t1": time.time(), "steady_steps": n * per_iter,
        "gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20) if a.device == "cuda" else 0,
    }
    with open(a.out, "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    sys.exit(main())
