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

    # Generate only PNG summary images
    uv run python scripts/diagnostics.py --png-only --num-flights 5

    # Generate GIF animations
    uv run python scripts/diagnostics.py --gif-only --num-flights 3

    # Generate both PNG and GIF for multiple flights
    uv run python scripts/diagnostics.py --video-only --num-flights 10 --video-format gif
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
        "--png-only",
        action="store_true",
        help="Only generate PNG summary images (no video/gif)",
    )
    parser.add_argument(
        "--gif-only",
        action="store_true",
        help="Only generate GIF animations (no PNG or mp4)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        default=True,
        help="Generate all diagnostics and video (default)",
    )
    parser.add_argument(
        "--num-flights",
        type=int,
        default=1,
        help="Number of flights to generate (each saved separately)",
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
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible flights (default: random)",
    )

    args = parser.parse_args()

    # Determine what to generate
    # png-only and gif-only imply video-only behavior (skip IL/PPO diagnostics)
    video_mode = args.video_only or args.png_only or args.gif_only
    generate_il = not args.ppo_only and not video_mode
    generate_ppo = not args.il_only and not video_mode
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

    # Generate video/png/gif
    if generate_video:
        print("\n" + "-" * 40)
        if args.png_only:
            print(f"Generating {args.num_flights} PNG Summary Image(s)...")
        elif args.gif_only:
            print(f"Generating {args.num_flights} GIF Animation(s)...")
        else:
            print(f"Generating {args.num_flights} Flight Video(s)...")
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
                import numpy as np
                import torch

                from soaring_rl.models.lstm_policy import LSTMPolicy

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

            # Import environment components
            from soaring_rl.envs import NormalizedObservationWrapper, SoaringEnv, load_normalizer

            # Load normalizer once
            normalizer = None
            if not args.no_normalizer and Path(args.normalizer).exists():
                normalizer = load_normalizer(args.normalizer)

            # Generate multiple flights
            all_stats = []
            for flight_idx in range(args.num_flights):
                flight_num = flight_idx + 1
                print(f"\n--- Flight {flight_num}/{args.num_flights} ---")

                # Create environment with unique seed for each flight
                flight_seed = None
                if args.seed is not None:
                    flight_seed = args.seed + flight_idx
                    print(f"  Using seed: {flight_seed}")

                env = SoaringEnv(
                    task_distance_km=args.task_distance,
                    thermal_density=args.thermal_density,
                    wind_speed=5.0,
                    seed=flight_seed,
                )
                if normalizer is not None:
                    env = NormalizedObservationWrapper(env, normalizer)

                # Create fresh renderer for each flight
                renderer = VideoRenderer(
                    output_dir=args.video_dir,
                    fps=args.video_fps,
                )

                print(f"Recording flight {flight_num}...")
                stats = renderer.record_episode(
                    model=model,
                    env=env,
                    max_steps=args.video_steps,
                )
                stats['flight_num'] = flight_num
                all_stats.append(stats)

                print(f"Flight {flight_num} stats: steps={stats['steps']}, "
                      f"reward={stats['total_reward']:.1f}, "
                      f"finished={stats['task_finished']}")

                # Determine filenames based on number of flights
                if args.num_flights == 1:
                    png_filename = "flight_summary.png"
                    gif_filename = "flight.gif"
                    video_filename = f"flight.{args.video_format}"
                else:
                    png_filename = f"flight_{flight_num:03d}.png"
                    gif_filename = f"flight_{flight_num:03d}.gif"
                    video_filename = f"flight_{flight_num:03d}.{args.video_format}"

                # Generate PNG summary (always for png-only, or if not gif-only)
                if args.png_only or not args.gif_only:
                    print(f"  Saving PNG: {png_filename}")
                    renderer.render_summary_image(png_filename)

                # Generate GIF (for gif-only, or if format is gif)
                if args.gif_only:
                    print(f"  Rendering GIF: {gif_filename}")
                    renderer.render(
                        gif_filename,
                        max_frames=args.video_frames,
                    )
                # Generate video if not png-only and not summary-only
                elif not args.png_only and not args.summary_only:
                    print(f"  Rendering {args.video_format.upper()}: {video_filename}")
                    renderer.render(
                        video_filename,
                        max_frames=args.video_frames,
                    )

            # Print summary for multiple flights
            if args.num_flights > 1:
                print("\n" + "-" * 40)
                print("Summary of all flights:")
                completed = sum(1 for s in all_stats if s['task_finished'])
                avg_reward = sum(s['total_reward'] for s in all_stats) / len(all_stats)
                avg_steps = sum(s['steps'] for s in all_stats) / len(all_stats)
                print(f"  Completed: {completed}/{args.num_flights} ({100*completed/args.num_flights:.1f}%)")
                print(f"  Avg reward: {avg_reward:.1f}")
                print(f"  Avg steps: {avg_steps:.0f}")

            print("\nVideo/image generation complete!")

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
