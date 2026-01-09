"""
Video rendering for trained soaring agents.

Creates animated visualizations showing:
- Bird's eye view (top-down)
- Side view (altitude profile)
- Glider trajectory with thermals
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import Circle, FancyArrow, Polygon
    from matplotlib.collections import PatchCollection
    import matplotlib.animation as animation
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

try:
    import imageio_ffmpeg
    FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()
    HAS_FFMPEG = True
except ImportError:
    FFMPEG_PATH = None
    HAS_FFMPEG = False


@dataclass
class FrameData:
    """Data for a single animation frame."""
    time: float
    x: float
    y: float
    alt: float
    heading: float
    bank: float
    groundspeed: float
    climb_rate: float
    waypoint_name: str
    dist_to_wp: float
    task_started: bool
    task_finished: bool


class VideoRenderer:
    """
    Render video of trained agent flying a soaring task.

    Creates dual-view animation:
    - Bird's eye view showing horizontal path and thermals
    - Side view showing altitude profile

    Usage:
        renderer = VideoRenderer()
        renderer.record_episode(model, env)
        renderer.render('output.mp4')
    """

    def __init__(
        self,
        output_dir: str = "videos",
        fps: int = 10,
        dpi: int = 100,
        figsize: Tuple[int, int] = (16, 9),
    ):
        """
        Initialize video renderer.

        Args:
            output_dir: Directory for saving videos
            fps: Frames per second
            dpi: Figure DPI
            figsize: Figure size in inches
        """
        if not HAS_MATPLOTLIB:
            raise ImportError("matplotlib required for video rendering")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.dpi = dpi
        self.figsize = figsize

        self.frames: List[FrameData] = []
        self.thermals: List[dict] = []
        self.waypoints: List[dict] = []
        self.trajectory: List[Tuple[float, float, float]] = []

    def record_episode(
        self,
        model,
        env,
        max_steps: int = 3600,
        deterministic: bool = True,
    ) -> Dict:
        """
        Record an episode for video rendering.

        Args:
            model: Trained policy (SB3 model)
            env: SoaringEnv instance
            max_steps: Maximum steps to record
            deterministic: Use deterministic actions

        Returns:
            Episode statistics
        """
        self.frames = []
        self.trajectory = []

        obs, info = env.reset()

        base_env = env.unwrapped if hasattr(env, "unwrapped") else env

        # Store thermal positions
        self.thermals = []
        if hasattr(base_env, 'thermals') and base_env.thermals:
            for thermal in base_env.thermals.thermals:
                self.thermals.append({
                    'x': thermal.x,
                    'y': thermal.y,
                    'radius': thermal.radius,
                    'strength': thermal.strength,
                })

        # Store waypoints
        self.waypoints = []
        if hasattr(base_env, 'task') and base_env.task:
            for wp in base_env.task.waypoints:
                self.waypoints.append({
                    'x': wp.x,
                    'y': wp.y,
                    'radius': wp.radius,
                    'name': wp.name,
                })

        total_reward = 0
        step = 0
        state = None
        episode_start = np.ones((1,), dtype=bool)

        while step < max_steps:
            # Record frame
            frame = FrameData(
                time=info['time'],
                x=info['position'][0],
                y=info['position'][1],
                alt=info['altitude'],
                heading=np.radians(info['heading']),
                bank=np.radians(info['bank_angle']),
                groundspeed=info['groundspeed'],
                climb_rate=info['climb_rate'],
                waypoint_name=info['current_waypoint'],
                dist_to_wp=info['dist_to_waypoint'],
                task_started=info['task_started'],
                task_finished=info['task_finished'],
            )
            self.frames.append(frame)
            self.trajectory.append((frame.x, frame.y, frame.alt))

            # Step environment
            action, state = model.predict(
                obs,
                state=state,
                episode_start=episode_start,
                deterministic=deterministic,
            )
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1

            if terminated or truncated:
                # Record final frame
                frame = FrameData(
                    time=info['time'],
                    x=info['position'][0],
                    y=info['position'][1],
                    alt=info['altitude'],
                    heading=np.radians(info['heading']),
                    bank=np.radians(info['bank_angle']),
                    groundspeed=info['groundspeed'],
                    climb_rate=info['climb_rate'],
                    waypoint_name=info['current_waypoint'],
                    dist_to_wp=info['dist_to_waypoint'],
                    task_started=info['task_started'],
                    task_finished=info['task_finished'],
                )
                self.frames.append(frame)
                self.trajectory.append((frame.x, frame.y, frame.alt))
                break

            episode_start = np.zeros((1,), dtype=bool)

        return {
            'steps': step,
            'total_reward': total_reward,
            'task_finished': info['task_finished'],
            'final_altitude': info['altitude'],
        }

    def render(
        self,
        filename: str = "flight.mp4",
        show_thermals: bool = True,
        trail_length: int = 100,
    ) -> str:
        """
        Render recorded episode to video.

        Args:
            filename: Output filename
            show_thermals: Whether to show thermal locations
            trail_length: Length of trajectory trail to show

        Returns:
            Path to saved video
        """
        if not self.frames:
            raise ValueError("No frames recorded. Call record_episode first.")

        # Create figure with two views
        fig = plt.figure(figsize=self.figsize, facecolor='white')

        # Bird's eye view (left, larger)
        ax_top = fig.add_axes([0.05, 0.1, 0.55, 0.8])

        # Side view (right, smaller)
        ax_side = fig.add_axes([0.65, 0.55, 0.3, 0.35])

        # Info panel (bottom right)
        ax_info = fig.add_axes([0.65, 0.1, 0.3, 0.35])
        ax_info.axis('off')

        # Calculate bounds
        xs = [f.x for f in self.frames]
        ys = [f.y for f in self.frames]
        alts = [f.alt for f in self.frames]

        x_margin = max(5000, (max(xs) - min(xs)) * 0.1)
        y_margin = max(5000, (max(ys) - min(ys)) * 0.1)

        x_min, x_max = min(xs) - x_margin, max(xs) + x_margin
        y_min, y_max = min(ys) - y_margin, max(ys) + y_margin

        # Include waypoints in bounds
        for wp in self.waypoints:
            x_min = min(x_min, wp['x'] - 5000)
            x_max = max(x_max, wp['x'] + 5000)
            y_min = min(y_min, wp['y'] - 5000)
            y_max = max(y_max, wp['y'] + 5000)

        def init():
            ax_top.set_xlim(x_min, x_max)
            ax_top.set_ylim(y_min, y_max)
            ax_top.set_aspect('equal')
            ax_top.set_xlabel('East (m)')
            ax_top.set_ylabel('North (m)')
            ax_top.set_title("Bird's Eye View", fontweight='bold')
            ax_top.grid(True, alpha=0.3)

            ax_side.set_xlim(0, len(self.frames))
            ax_side.set_ylim(0, max(alts) * 1.2)
            ax_side.set_xlabel('Time (s)')
            ax_side.set_ylabel('Altitude (m)')
            ax_side.set_title('Altitude Profile', fontweight='bold')
            ax_side.grid(True, alpha=0.3)

            return []

        def draw_glider(ax, x, y, heading, bank, scale=1000):
            """Draw a simple glider icon."""
            # Glider shape (pointing up)
            wingspan = scale
            length = scale * 0.6

            # Rotate based on heading
            cos_h, sin_h = np.cos(heading), np.sin(heading)

            # Wing points
            wing_left = (-wingspan/2, 0)
            wing_right = (wingspan/2, 0)
            nose = (0, length/2)
            tail = (0, -length/2)

            # Rotate and translate
            def transform(px, py):
                rx = px * cos_h - py * sin_h + x
                ry = px * sin_h + py * cos_h + y
                return rx, ry

            # Draw fuselage
            nose_t = transform(*nose)
            tail_t = transform(*tail)
            ax.plot([tail_t[0], nose_t[0]], [tail_t[1], nose_t[1]],
                   'k-', linewidth=2)

            # Draw wings (with bank indication)
            wl = transform(*wing_left)
            wr = transform(*wing_right)
            ax.plot([wl[0], wr[0]], [wl[1], wr[1]], 'k-', linewidth=3)

            # Bank indicator (wing tips at different heights shown by color)
            if abs(bank) > 0.1:
                if bank > 0:  # Right bank
                    ax.plot(*wr, 'ro', markersize=4)
                else:  # Left bank
                    ax.plot(*wl, 'ro', markersize=4)

        def animate(frame_idx):
            ax_top.clear()
            ax_side.clear()
            ax_info.clear()

            ax_top.set_xlim(x_min, x_max)
            ax_top.set_ylim(y_min, y_max)
            ax_top.set_aspect('equal')
            ax_top.set_xlabel('East (m)')
            ax_top.set_ylabel('North (m)')
            ax_top.set_title("Bird's Eye View", fontweight='bold')
            ax_top.grid(True, alpha=0.3)

            frame = self.frames[frame_idx]

            # Draw thermals
            if show_thermals:
                for thermal in self.thermals:
                    # Color based on strength
                    alpha = min(thermal['strength'] / 2.0, 0.5)
                    circle = Circle((thermal['x'], thermal['y']),
                                   thermal['radius'],
                                   facecolor='orange', alpha=alpha,
                                   edgecolor='darkorange', linewidth=1)
                    ax_top.add_patch(circle)

            # Draw waypoints
            for wp in self.waypoints:
                color = 'green' if wp['name'] == 'Start' else 'red' if wp['name'] == 'Finish' else 'blue'
                circle = Circle((wp['x'], wp['y']), wp['radius'],
                               facecolor='none', edgecolor=color,
                               linewidth=2, linestyle='--')
                ax_top.add_patch(circle)
                ax_top.text(wp['x'], wp['y'] + wp['radius'] + 1000,
                           wp['name'], ha='center', fontsize=8)

            # Draw trajectory trail
            start_idx = max(0, frame_idx - trail_length)
            trail_x = [self.trajectory[i][0] for i in range(start_idx, frame_idx + 1)]
            trail_y = [self.trajectory[i][1] for i in range(start_idx, frame_idx + 1)]

            if len(trail_x) > 1:
                # Color by climb rate
                trail_colors = []
                for i in range(start_idx, frame_idx + 1):
                    cr = self.frames[i].climb_rate
                    if cr > 0.5:
                        trail_colors.append('#2ecc71')  # Green for climbing
                    elif cr < -0.5:
                        trail_colors.append('#e74c3c')  # Red for sinking
                    else:
                        trail_colors.append('#3498db')  # Blue for level

                for i in range(len(trail_x) - 1):
                    ax_top.plot(trail_x[i:i+2], trail_y[i:i+2],
                               color=trail_colors[i], linewidth=2, alpha=0.7)

            # Draw glider
            draw_glider(ax_top, frame.x, frame.y, frame.heading, frame.bank,
                       scale=(x_max - x_min) / 30)

            # Draw direction indicator
            arrow_len = (x_max - x_min) / 20
            ax_top.arrow(frame.x, frame.y,
                        arrow_len * np.sin(frame.heading),
                        arrow_len * np.cos(frame.heading),
                        head_width=arrow_len/3, head_length=arrow_len/4,
                        fc='black', ec='black')

            # Side view - altitude profile
            ax_side.set_xlim(0, len(self.frames))
            ax_side.set_ylim(0, max(alts) * 1.2)
            ax_side.set_xlabel('Time (s)')
            ax_side.set_ylabel('Altitude (m)')
            ax_side.set_title('Altitude Profile', fontweight='bold')
            ax_side.grid(True, alpha=0.3)

            # Draw altitude history
            alt_history = [self.frames[i].alt for i in range(frame_idx + 1)]
            ax_side.fill_between(range(len(alt_history)), alt_history,
                                alpha=0.3, color='#3498db')
            ax_side.plot(range(len(alt_history)), alt_history,
                        color='#2980b9', linewidth=2)

            # Current position marker
            ax_side.plot(frame_idx, frame.alt, 'ro', markersize=8)

            # Minimum altitude line
            ax_side.axhline(y=150, color='red', linestyle='--', alpha=0.5, label='Min Alt')

            # Info panel
            ax_info.axis('off')
            ax_info.set_xlim(0, 1)
            ax_info.set_ylim(0, 1)

            status = "COMPLETED" if frame.task_finished else "IN PROGRESS" if frame.task_started else "NOT STARTED"
            status_color = '#2ecc71' if frame.task_finished else '#f39c12' if frame.task_started else '#e74c3c'

            info_text = [
                f"Time: {frame.time:.0f}s",
                f"Altitude: {frame.alt:.0f}m",
                f"Groundspeed: {frame.groundspeed:.1f}m/s",
                f"Climb: {frame.climb_rate:+.1f}m/s",
                f"Bank: {np.degrees(frame.bank):.0f}°",
                "",
                f"Waypoint: {frame.waypoint_name}",
                f"Distance: {frame.dist_to_wp/1000:.1f}km",
                "",
                f"Status: {status}",
            ]

            ax_info.text(0.1, 0.95, '\n'.join(info_text),
                        transform=ax_info.transAxes,
                        fontsize=11, verticalalignment='top',
                        fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            # Climb indicator
            climb_color = '#2ecc71' if frame.climb_rate > 0.5 else '#e74c3c' if frame.climb_rate < -0.5 else '#f39c12'
            ax_info.add_patch(plt.Rectangle((0.7, 0.1), 0.2, 0.3,
                                           facecolor=climb_color, alpha=0.7))
            ax_info.text(0.8, 0.25, f"{frame.climb_rate:+.1f}\nm/s",
                        ha='center', va='center', fontsize=10, fontweight='bold')

            return []

        # Create animation
        print(f"Rendering {len(self.frames)} frames...")
        anim = animation.FuncAnimation(
            fig, animate, init_func=init,
            frames=len(self.frames),
            interval=1000/self.fps,
            blit=False,
        )

        # Save video
        output_path = self.output_dir / filename

        try:
            # Try ffmpeg writer first, using bundled ffmpeg from imageio-ffmpeg
            if HAS_FFMPEG and FFMPEG_PATH:
                plt.rcParams['animation.ffmpeg_path'] = FFMPEG_PATH
            writer = animation.FFMpegWriter(fps=self.fps, bitrate=2000)
            anim.save(str(output_path), writer=writer, dpi=self.dpi)
        except Exception as e:
            print(f"FFmpeg not available, trying pillow: {e}")
            try:
                # Fallback to pillow for GIF
                output_path = output_path.with_suffix('.gif')
                writer = animation.PillowWriter(fps=self.fps)
                anim.save(str(output_path), writer=writer, dpi=self.dpi//2)
            except Exception as e2:
                print(f"Pillow failed, saving frames as images: {e2}")
                # Last resort: save individual frames
                frames_dir = self.output_dir / "frames"
                frames_dir.mkdir(exist_ok=True)
                for i in range(0, len(self.frames), max(1, len(self.frames)//100)):
                    animate(i)
                    fig.savefig(frames_dir / f"frame_{i:04d}.png", dpi=self.dpi//2)
                print(f"Saved frames to: {frames_dir}")
                plt.close(fig)
                return str(frames_dir)

        plt.close(fig)
        print(f"Saved video to: {output_path}")
        return str(output_path)

    def render_summary_image(
        self,
        filename: str = "flight_summary.png",
    ) -> str:
        """
        Render a single summary image of the flight.

        Args:
            filename: Output filename

        Returns:
            Path to saved image
        """
        if not self.frames:
            raise ValueError("No frames recorded. Call record_episode first.")

        fig, axes = plt.subplots(1, 2, figsize=(14, 7))

        # Bird's eye view with full trajectory
        ax_top = axes[0]

        # Calculate bounds
        xs = [f.x for f in self.frames]
        ys = [f.y for f in self.frames]

        x_margin = max(5000, (max(xs) - min(xs)) * 0.1)
        y_margin = max(5000, (max(ys) - min(ys)) * 0.1)

        x_min, x_max = min(xs) - x_margin, max(xs) + x_margin
        y_min, y_max = min(ys) - y_margin, max(ys) + y_margin

        for wp in self.waypoints:
            x_min = min(x_min, wp['x'] - 5000)
            x_max = max(x_max, wp['x'] + 5000)
            y_min = min(y_min, wp['y'] - 5000)
            y_max = max(y_max, wp['y'] + 5000)

        ax_top.set_xlim(x_min, x_max)
        ax_top.set_ylim(y_min, y_max)
        ax_top.set_aspect('equal')
        ax_top.set_xlabel('East (m)')
        ax_top.set_ylabel('North (m)')
        ax_top.set_title("Flight Path (Bird's Eye View)", fontweight='bold')
        ax_top.grid(True, alpha=0.3)

        # Draw thermals
        for thermal in self.thermals:
            alpha = min(thermal['strength'] / 2.0, 0.3)
            circle = Circle((thermal['x'], thermal['y']),
                           thermal['radius'],
                           facecolor='orange', alpha=alpha,
                           edgecolor='darkorange', linewidth=0.5)
            ax_top.add_patch(circle)

        # Draw waypoints
        for wp in self.waypoints:
            color = 'green' if wp['name'] == 'Start' else 'red' if wp['name'] == 'Finish' else 'blue'
            circle = Circle((wp['x'], wp['y']), wp['radius'],
                           facecolor='none', edgecolor=color,
                           linewidth=2, linestyle='--')
            ax_top.add_patch(circle)
            ax_top.text(wp['x'], wp['y'] + wp['radius'] + 1000,
                       wp['name'], ha='center', fontsize=9)

        # Draw full trajectory colored by climb rate
        for i in range(len(self.frames) - 1):
            cr = self.frames[i].climb_rate
            if cr > 0.5:
                color = '#2ecc71'
            elif cr < -0.5:
                color = '#e74c3c'
            else:
                color = '#3498db'
            ax_top.plot([self.frames[i].x, self.frames[i+1].x],
                       [self.frames[i].y, self.frames[i+1].y],
                       color=color, linewidth=1.5, alpha=0.7)

        # Mark start and end
        ax_top.plot(self.frames[0].x, self.frames[0].y, 'go', markersize=10, label='Start')
        ax_top.plot(self.frames[-1].x, self.frames[-1].y, 'r^', markersize=10, label='End')
        ax_top.legend()

        # Altitude profile
        ax_side = axes[1]
        times = [f.time for f in self.frames]
        alts = [f.alt for f in self.frames]
        climbs = [f.climb_rate for f in self.frames]

        ax_side.fill_between(times, alts, alpha=0.3, color='#3498db')
        ax_side.plot(times, alts, color='#2980b9', linewidth=2, label='Altitude')
        ax_side.axhline(y=150, color='red', linestyle='--', alpha=0.5, label='Min Alt')
        ax_side.set_xlabel('Time (s)')
        ax_side.set_ylabel('Altitude (m)')
        ax_side.set_title('Altitude Profile', fontweight='bold')
        ax_side.grid(True, alpha=0.3)
        ax_side.legend()

        # Add summary stats
        final_frame = self.frames[-1]
        status = "COMPLETED" if final_frame.task_finished else "CRASHED" if final_frame.alt < 150 else "TIMEOUT"

        fig.suptitle(f'Flight Summary - {status}', fontsize=14, fontweight='bold')

        output_path = self.output_dir / filename
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"Saved summary to: {output_path}")
        return str(output_path)
