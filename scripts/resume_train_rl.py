#!/usr/bin/env python3
"""
Resume PPO training from an existing checkpoint on Windows-safe entrypoint.

Usage:
    uv run python scripts/resume_train_rl.py --target-timesteps 5000000
    uv run python scripts/resume_train_rl.py --model checkpoints/ppo/final_model.zip
"""

import argparse
import multiprocessing as mp
from pathlib import Path

import torch

from soaring_rl.envs import SoaringEnv
from soaring_rl.rl import PPOTrainer
from soaring_rl.rl.curriculum import CurriculumManager


def _resolve_model_path(checkpoint_dir: Path, model_path: str | None) -> Path:
    if model_path:
        candidate = Path(model_path)
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Model not found: {candidate}")

    for name in ("best_model.zip", "final_model.zip"):
        candidate = checkpoint_dir / name
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"No model found in {checkpoint_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume PPO training from checkpoint")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints/ppo",
        help="PPO checkpoint directory",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model path (defaults to best_model.zip if present)",
    )
    parser.add_argument(
        "--target-timesteps",
        type=int,
        default=5_000_000,
        help="Target total timesteps to reach",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=8,
        help="Number of parallel environments",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=10_000,
        help="Evaluation frequency (timesteps)",
    )
    parser.add_argument(
        "--save-freq",
        type=int,
        default=50_000,
        help="Checkpoint save frequency (timesteps)",
    )
    parser.add_argument(
        "--normalizer",
        type=str,
        default="checkpoints/bc/normalizer.npz",
        help="Path to IL normalizer for observation scaling",
    )
    parser.add_argument(
        "--curriculum-level",
        type=str,
        default="easy",
        choices=["easy", "medium", "hard", "expert"],
        help="Starting curriculum level",
    )

    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    model_path = _resolve_model_path(checkpoint_dir, args.model)
    normalizer_path = Path(args.normalizer)

    curriculum = CurriculumManager()
    level_names = [level.name for level in curriculum.levels]
    if args.curriculum_level in level_names:
        curriculum.current_level_idx = level_names.index(args.curriculum_level)

    config = curriculum.get_env_config()
    env = SoaringEnv(
        task_distance_km=config["task_distance_km"],
        thermal_density=config["thermal_density"],
        wind_speed=config["wind_speed"],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    trainer = PPOTrainer(
        env=env,
        bc_checkpoint=None,
        n_envs=args.n_envs,
        device=device,
        tensorboard_log="tensorboard_logs/ppo",
        checkpoint_dir=str(checkpoint_dir),
        normalizer_path=str(normalizer_path) if normalizer_path.exists() else None,
        curriculum=curriculum,
    )

    trainer.load(str(model_path))
    current_steps = trainer.model.num_timesteps
    remaining = max(0, args.target_timesteps - current_steps)

    print(f"Loaded model: {model_path}")
    print(f"Current timesteps: {current_steps:,}")
    print(f"Target timesteps: {args.target_timesteps:,}")
    print(f"Remaining timesteps: {remaining:,}")

    if remaining <= 0:
        print("Target timesteps already reached; skipping training.")
        return

    trainer.train(
        total_timesteps=remaining,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        reset_num_timesteps=False,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
