#!/usr/bin/env python3
"""
Generate training diagnostics and render agent videos.

Creates plots showing:
- IL/BC training metrics and loss curves
- PPO training progress from TensorBoard logs
- Video rendering of trained agent flying

Usage:
    uv run python scripts/diagnostics.py
    uv run python scripts/diagnostics.py --il-only
    uv run python scripts/diagnostics.py --video-only --model checkpoints/ppo/best_model.zip
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(
        description="Generate training diagnostics and agent videos"
    )

    # What to generate
    parser.add_argument(
        "--il-only",
        action="store_true",
        help="Only generate IL diagnostics",
    )
    parser.add_argument(
        "--ppo-only",
        action="store_true",
        help="Only generate PPO diagnostics",
    )
    parser.add_argument(
        "--video-only",
        action="store_true",
        help="Only generate video",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        default=True,
        help="Generate all diagnostics and video (default)",
    )

    # Paths
    parser.add_argument(
        "--bc-dir",
        type=str,
        default="checkpoints/bc",
        help="BC checkpoint directory",
    )
    parser.add_argument(
        "--ppo-dir",
        type=str,
        default="checkpoints/ppo",
        help="PPO checkpoint directory",
    )
    parser.add_argument(
        "--tensorboard-dir",
        type=str,
        default="tensorboard_logs/ppo",
        help="TensorBoard log directory",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model checkpoint for video (default: best_model.zip)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="plots",
        help="Output directory for plots",
    )
    parser.add_argument(
        "--video-dir",
        type=str,
        default="videos",
        help="Output directory for videos",
    )
    parser.add_argument(
        "--normalizer",
        type=str,
        default="checkpoints/bc/normalizer.npz",
        help="Path to IL normalizer for observation scaling",
    )
    parser.add_argument(
        "--no-normalizer",
        action="store_true",
        help="Disable observation normalization for video",
    )

    # Video options
    parser.add_argument(
        "--video-steps",
        type=int,
        default=1800,
        help="Maximum steps for video recording",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=10,
        help="Video frames per second",
    )
    parser.add_argument(
        "--video-frames",
        type=int,
        default=300,
        help="Maximum frames to render (subsamples if needed)",
    )
    parser.add_argument(
        "--video-format",
        type=str,
        default="mp4",
        choices=["gif", "mp4", "avi"],
        help="Video output format (mp4 recommended with OpenCV)",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only generate summary image, not full video",
    )

    # Environment options
    parser.add_argument(
        "--task-distance",
        type=float,
        default=50.0,
        help="Task distance (km) for video",
    )
    parser.add_argument(
        "--thermal-density",
        type=float,
        default=0.3,
        help="Thermal density for video",
    )

    args = parser.parse_args()

    # Determine what to generate
    generate_il = not args.ppo_only and not args.video_only
    generate_ppo = not args.il_only and not args.video_only
    generate_video = not args.il_only and not args.ppo_only

    print("=" * 60)
    print("Soaring-RL: Training Diagnostics")
    print("=" * 60)

    # Import here to avoid slow startup
    from soaring_rl.evaluation import DiagnosticsPlotter, VideoRenderer

    # Generate IL diagnostics
    if generate_il:
        print("\n" + "-" * 40)
        print("Generating IL/BC Diagnostics...")
        print("-" * 40)

        try:
            plotter = DiagnosticsPlotter(output_dir=args.output_dir)
            plotter.plot_il_training(checkpoint_dir=args.bc_dir)
            print("IL diagnostics complete!")
        except Exception as e:
            print(f"Error generating IL diagnostics: {e}")

    # Generate PPO diagnostics
    if generate_ppo:
        print("\n" + "-" * 40)
        print("Generating PPO Diagnostics...")
        print("-" * 40)

        try:
            plotter = DiagnosticsPlotter(output_dir=args.output_dir)
            plotter.plot_ppo_training(
                tensorboard_dir=args.tensorboard_dir,
                checkpoint_dir=args.ppo_dir,
            )
            print("PPO diagnostics complete!")
        except Exception as e:
            print(f"Error generating PPO diagnostics: {e}")

    # Generate comparison
    if generate_il and generate_ppo:
        print("\n" + "-" * 40)
        print("Generating IL vs PPO Comparison...")
        print("-" * 40)

        try:
            plotter = DiagnosticsPlotter(output_dir=args.output_dir)
            plotter.plot_comparison(
                bc_dir=args.bc_dir,
                ppo_dir=args.ppo_dir,
            )
            print("Comparison complete!")
        except Exception as e:
            print(f"Error generating comparison: {e}")

    # Generate video
    if generate_video:
        print("\n" + "-" * 40)
        print("Generating Agent Video...")
        print("-" * 40)

        try:
            # Determine model path
            if args.model:
                model_path = args.model
            else:
                # Try PPO first, then BC
                ppo_path = Path(args.ppo_dir) / "best_model.zip"
                if ppo_path.exists():
                    model_path = str(ppo_path)
                else:
                    model_path = str(Path(args.bc_dir) / "best_model.pt")

            print(f"Loading model from: {model_path}")

            # Load model
            if model_path.endswith('.zip'):
                from stable_baselines3 import PPO
                model = PPO.load(model_path)
                print("Loaded PPO model")
            else:
                # Load BC model and wrap for prediction
                from soaring_rl.models.lstm_policy import LSTMPolicy
                import torch
                import numpy as np

                bc_model = LSTMPolicy.load(model_path)
                bc_model.eval()

                class BCWrapper:
                    def __init__(self, model):
                        self.model = model
                        self._hidden = None

                    def predict(self, obs, state=None, episode_start=None, deterministic=True):
                        with torch.no_grad():
                            if isinstance(obs, np.ndarray):
                                obs = torch.FloatTensor(obs).unsqueeze(0).unsqueeze(0)
                            action, self._hidden = self.model(obs, self._hidden)
                            return action.squeeze().numpy(), self._hidden

                model = BCWrapper(bc_model)
                print("Loaded BC model")

            # Create environment
            from soaring_rl.envs import SoaringEnv, NormalizedObservationWrapper, load_normalizer

            env = SoaringEnv(
                task_distance_km=args.task_distance,
                thermal_density=args.thermal_density,
                wind_speed=5.0,
            )
            if not args.no_normalizer and Path(args.normalizer).exists():
                normalizer = load_normalizer(args.normalizer)
                env = NormalizedObservationWrapper(env, normalizer)

            # Record and render
            renderer = VideoRenderer(
                output_dir=args.video_dir,
                fps=args.video_fps,
            )

            print("Recording episode...")
            stats = renderer.record_episode(
                model=model,
                env=env,
                max_steps=args.video_steps,
            )

            print(f"Episode stats: {stats}")

            # Generate summary image
            renderer.render_summary_image("flight_summary.png")

            # Generate full video if not summary-only
            if not args.summary_only:
                video_filename = f"flight.{args.video_format}"
                print(f"Rendering {args.video_format.upper()} video...")
                renderer.render(
                    video_filename,
                    max_frames=args.video_frames,
                )

            print("Video generation complete!")

        except Exception as e:
            import traceback
            print(f"Error generating video: {e}")
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("Diagnostics Complete!")
    print(f"Plots saved to: {args.output_dir}/")
    print(f"Videos saved to: {args.video_dir}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
