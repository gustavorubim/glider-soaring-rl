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
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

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
        max_frames: int = 300,
        progress_interval: int = 50,
    ) -> str:
        """
        Render recorded episode to video using fast OpenCV rendering.

        Falls back to matplotlib if OpenCV is not available.

        Args:
            filename: Output filename (.mp4 or .gif)
            show_thermals: Whether to show thermal locations
            trail_length: Length of trajectory trail to show
            max_frames: Maximum frames to render (subsamples if needed)
            progress_interval: Print progress every N frames

        Returns:
            Path to saved video
        """
        if not self.frames:
            raise ValueError("No frames recorded. Call record_episode first.")

        # Use fast OpenCV renderer if available
        if HAS_CV2:
            return self._render_opencv(
                filename, show_thermals, trail_length, max_frames, progress_interval
            )
        else:
            print("OpenCV not available, using slower matplotlib renderer.")
            print("Install opencv-python for 10x faster rendering: pip install opencv-python")
            return self._render_matplotlib(
                filename, show_thermals, trail_length, max_frames, progress_interval
            )

    def _render_opencv(
        self,
        filename: str,
        show_thermals: bool,
        trail_length: int,
        max_frames: int,
        progress_interval: int,
    ) -> str:
        """Fast OpenCV-based renderer (10-50x faster than matplotlib)."""
        import time
        start_time = time.time()

        # Video dimensions
        width, height = 1280, 720
        top_view_width = int(width * 0.65)
        side_panel_x = top_view_width + 10

        # Subsample frames if too many
        total_frames = len(self.frames)
        if total_frames > max_frames:
            step = total_frames // max_frames
            frame_indices = list(range(0, total_frames, step))[:max_frames]
            print(f"Subsampling {total_frames} frames to {len(frame_indices)} frames")
        else:
            frame_indices = list(range(total_frames))

        # Calculate world bounds
        xs = [f.x for f in self.frames]
        ys = [f.y for f in self.frames]
        alts = [f.alt for f in self.frames]

        x_margin = max(5000, (max(xs) - min(xs)) * 0.15)
        y_margin = max(5000, (max(ys) - min(ys)) * 0.15)

        x_min, x_max = min(xs) - x_margin, max(xs) + x_margin
        y_min, y_max = min(ys) - y_margin, max(ys) + y_margin

        for wp in self.waypoints:
            x_min = min(x_min, wp['x'] - 5000)
            x_max = max(x_max, wp['x'] + 5000)
            y_min = min(y_min, wp['y'] - 5000)
            y_max = max(y_max, wp['y'] + 5000)

        max_alt = max(alts) * 1.1
        min_alt = 0

        # Coordinate transform functions
        def world_to_screen(wx, wy):
            sx = int(20 + (wx - x_min) / (x_max - x_min) * (top_view_width - 40))
            sy = int(height - 40 - (wy - y_min) / (y_max - y_min) * (height - 80))
            return sx, sy

        def alt_to_screen(t_idx, alt):
            sx = int(side_panel_x + 20 + t_idx / len(self.frames) * (width - side_panel_x - 40))
            sy = int(height - 200 - (alt - min_alt) / (max_alt - min_alt) * 150)
            return sx, sy

        # Setup video writer
        output_path = self.output_dir / filename
        is_gif = output_path.suffix.lower() == '.gif'

        if is_gif:
            # For GIF: collect frames in memory, then batch-save with PIL (much faster)
            gif_frames = []
            out = None
            use_imageio = True
        else:
            # Use OpenCV VideoWriter for mp4/avi (fast)
            gif_frames = None
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(output_path), fourcc, self.fps, (width, height))
            if not out.isOpened():
                # Fallback to AVI
                output_path = output_path.with_suffix('.avi')
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(str(output_path), fourcc, self.fps, (width, height))
            use_imageio = False

        print(f"Rendering {len(frame_indices)} frames to {output_path}...")

        # Colors (BGR format for OpenCV)
        WHITE = (255, 255, 255)
        BLACK = (0, 0, 0)
        GRAY = (200, 200, 200)
        BLUE = (219, 152, 52)  # #3498db
        GREEN = (113, 204, 46)  # #2ecc71
        RED = (60, 76, 231)  # #e74c3c
        ORANGE = (0, 165, 255)  # thermal color
        DARK_BLUE = (185, 128, 41)  # #2980b9

        # Pre-render static background (grid, thermals, waypoints) ONCE for speed
        static_bg = np.ones((height, width, 3), dtype=np.uint8) * 255

        # Draw grid on static background
        for i in range(5):
            gx = int(20 + i * (top_view_width - 40) / 4)
            cv2.line(static_bg, (gx, 40), (gx, height - 40), GRAY, 1)
            gy = int(40 + i * (height - 80) / 4)
            cv2.line(static_bg, (20, gy), (top_view_width - 20, gy), GRAY, 1)

        # Draw thermals on static background (expensive alpha blending done once)
        if show_thermals:
            for thermal in self.thermals:
                tx, ty = world_to_screen(thermal['x'], thermal['y'])
                radius = int(thermal['radius'] / (x_max - x_min) * (top_view_width - 40))
                radius = max(5, min(radius, 100))
                alpha = min(thermal['strength'] / 2.0, 0.5)
                overlay = static_bg.copy()
                cv2.circle(overlay, (tx, ty), radius, ORANGE, -1)
                cv2.addWeighted(overlay, alpha, static_bg, 1 - alpha, 0, static_bg)
                cv2.circle(static_bg, (tx, ty), radius, ORANGE, 1)

        # Draw waypoints on static background
        for wp in self.waypoints:
            wx, wy = world_to_screen(wp['x'], wp['y'])
            radius = int(wp['radius'] / (x_max - x_min) * (top_view_width - 40))
            radius = max(10, min(radius, 50))
            color = GREEN if wp['name'] == 'Start' else RED if wp['name'] == 'Finish' else BLUE
            cv2.circle(static_bg, (wx, wy), radius, color, 2)
            cv2.putText(static_bg, wp['name'], (wx - 20, wy - radius - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        try:
            for render_idx, frame_idx in enumerate(frame_indices):
                # Start from pre-rendered static background (fast copy)
                img = static_bg.copy()

                frame = self.frames[frame_idx]

                # Draw trajectory trail
                start_idx = max(0, frame_idx - trail_length)
                trail_points = []
                for i in range(start_idx, frame_idx + 1):
                    tx, ty = world_to_screen(self.trajectory[i][0], self.trajectory[i][1])
                    trail_points.append((tx, ty))

                if len(trail_points) > 1:
                    for i in range(len(trail_points) - 1):
                        cr = self.frames[start_idx + i].climb_rate
                        color = GREEN if cr > 0.5 else RED if cr < -0.5 else BLUE
                        cv2.line(img, trail_points[i], trail_points[i + 1], color, 2)

                # Draw glider position
                gx, gy = world_to_screen(frame.x, frame.y)
                cv2.circle(img, (gx, gy), 8, BLACK, -1)
                cv2.circle(img, (gx, gy), 10, RED, 2)

                # Draw heading indicator
                arrow_len = 25
                hx = int(gx + arrow_len * np.sin(frame.heading))
                hy = int(gy - arrow_len * np.cos(frame.heading))
                cv2.arrowedLine(img, (gx, gy), (hx, hy), BLACK, 2, tipLength=0.3)

                # Draw altitude profile background
                cv2.rectangle(img, (side_panel_x, height - 370), (width - 10, height - 190), GRAY, 1)

                # Draw altitude history
                alt_points = []
                for i in range(frame_idx + 1):
                    ax, ay = alt_to_screen(i, self.frames[i].alt)
                    alt_points.append((ax, ay))

                if len(alt_points) > 1:
                    pts = np.array(alt_points, dtype=np.int32)
                    cv2.polylines(img, [pts], False, DARK_BLUE, 2)

                # Current altitude marker
                ax, ay = alt_to_screen(frame_idx, frame.alt)
                cv2.circle(img, (ax, ay), 5, RED, -1)

                # Min altitude line
                _, min_y = alt_to_screen(0, 150)
                cv2.line(img, (side_panel_x + 20, min_y), (width - 20, min_y), RED, 1)

                # Info panel
                status = "COMPLETED" if frame.task_finished else "IN PROGRESS" if frame.task_started else "NOT STARTED"
                info_lines = [
                    f"Time: {frame.time:.0f}s",
                    f"Alt: {frame.alt:.0f}m",
                    f"Speed: {frame.groundspeed:.1f}m/s",
                    f"Climb: {frame.climb_rate:+.1f}m/s",
                    f"Bank: {np.degrees(frame.bank):.0f} deg",
                    f"WP: {frame.waypoint_name}",
                    f"Dist: {frame.dist_to_wp/1000:.1f}km",
                    f"Status: {status}",
                ]

                y_offset = 50
                for line in info_lines:
                    cv2.putText(img, line, (side_panel_x + 20, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1)
                    y_offset += 22

                # Climb rate indicator box
                climb_color = GREEN if frame.climb_rate > 0.5 else RED if frame.climb_rate < -0.5 else ORANGE
                cv2.rectangle(img, (width - 80, 50), (width - 20, 120), climb_color, -1)
                cv2.putText(img, f"{frame.climb_rate:+.1f}", (width - 75, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
                cv2.putText(img, "m/s", (width - 65, 100),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)

                # Title
                cv2.putText(img, "Soaring Flight", (20, 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, BLACK, 2)

                # Write frame
                if use_imageio:
                    # Collect frame for batch GIF save (convert BGR to RGB)
                    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    gif_frames.append(rgb_img)
                else:
                    out.write(img)

                # Progress
                if (render_idx + 1) % progress_interval == 0 or render_idx == len(frame_indices) - 1:
                    pct = (render_idx + 1) / len(frame_indices) * 100
                    elapsed = time.time() - start_time
                    fps_actual = (render_idx + 1) / elapsed
                    print(f"  Progress: {render_idx + 1}/{len(frame_indices)} ({pct:.0f}%) - {fps_actual:.1f} fps")

        finally:
            if use_imageio:
                # Batch-save GIF using PIL (much faster than per-frame imageio)
                if gif_frames:
                    from PIL import Image
                    print(f"  Saving GIF ({len(gif_frames)} frames)...")
                    pil_frames = [Image.fromarray(f) for f in gif_frames]
                    duration_ms = int(1000 / self.fps)
                    pil_frames[0].save(
                        str(output_path),
                        save_all=True,
                        append_images=pil_frames[1:],
                        duration=duration_ms,
                        loop=0,
                        optimize=False,  # Skip optimization for speed
                    )
            else:
                out.release()

        elapsed = time.time() - start_time
        print(f"Saved video to: {output_path} ({elapsed:.1f}s)")
        return str(output_path)

    def _render_matplotlib(
        self,
        filename: str,
        show_thermals: bool,
        trail_length: int,
        max_frames: int,
        progress_interval: int,
    ) -> str:
        """Matplotlib-based renderer (slower fallback)."""
        if not HAS_IMAGEIO:
            raise ImportError("imageio required for video rendering")

        # Subsample frames if too many
        total_frames = len(self.frames)
        if total_frames > max_frames:
            step = total_frames // max_frames
            frame_indices = list(range(0, total_frames, step))[:max_frames]
            print(f"Subsampling {total_frames} frames to {len(frame_indices)} frames")
        else:
            frame_indices = list(range(total_frames))

        # Calculate bounds
        xs = [f.x for f in self.frames]
        ys = [f.y for f in self.frames]
        alts = [f.alt for f in self.frames]

        x_margin = max(5000, (max(xs) - min(xs)) * 0.1)
        y_margin = max(5000, (max(ys) - min(ys)) * 0.1)

        x_min, x_max = min(xs) - x_margin, max(xs) + x_margin
        y_min, y_max = min(ys) - y_margin, max(ys) + y_margin

        for wp in self.waypoints:
            x_min = min(x_min, wp['x'] - 5000)
            x_max = max(x_max, wp['x'] + 5000)
            y_min = min(y_min, wp['y'] - 5000)
            y_max = max(y_max, wp['y'] + 5000)

        max_alt = max(alts) * 1.2
        output_path = self.output_dir / filename
        is_gif = output_path.suffix.lower() == '.gif'

        fig = plt.Figure(figsize=(12, 7), facecolor='white')
        canvas = FigureCanvasAgg(fig)

        ax_top = fig.add_axes([0.05, 0.1, 0.55, 0.8])
        ax_side = fig.add_axes([0.65, 0.55, 0.3, 0.35])
        ax_info = fig.add_axes([0.65, 0.1, 0.3, 0.35])

        print(f"Rendering {len(frame_indices)} frames to {output_path}...")

        if is_gif:
            writer = imageio.get_writer(str(output_path), mode='I', fps=self.fps, loop=0)
        elif HAS_FFMPEG and FFMPEG_PATH:
            writer = imageio.get_writer(str(output_path), fps=self.fps, codec='libx264', quality=7)
        else:
            output_path = output_path.with_suffix('.gif')
            writer = imageio.get_writer(str(output_path), mode='I', fps=self.fps, loop=0)

        try:
            for render_idx, frame_idx in enumerate(frame_indices):
                ax_top.clear()
                ax_side.clear()
                ax_info.clear()

                frame = self.frames[frame_idx]

                ax_top.set_xlim(x_min, x_max)
                ax_top.set_ylim(y_min, y_max)
                ax_top.set_aspect('equal')
                ax_top.grid(True, alpha=0.3)

                if show_thermals:
                    for thermal in self.thermals:
                        circle = Circle((thermal['x'], thermal['y']), thermal['radius'],
                                       facecolor='orange', alpha=0.3, edgecolor='darkorange')
                        ax_top.add_patch(circle)

                for wp in self.waypoints:
                    color = 'green' if wp['name'] == 'Start' else 'red' if wp['name'] == 'Finish' else 'blue'
                    circle = Circle((wp['x'], wp['y']), wp['radius'],
                                   facecolor='none', edgecolor=color, linewidth=2)
                    ax_top.add_patch(circle)

                start_idx = max(0, frame_idx - trail_length)
                trail_x = [self.trajectory[i][0] for i in range(start_idx, frame_idx + 1)]
                trail_y = [self.trajectory[i][1] for i in range(start_idx, frame_idx + 1)]
                if len(trail_x) > 1:
                    ax_top.plot(trail_x, trail_y, color='#3498db', linewidth=2, alpha=0.7)

                ax_top.plot(frame.x, frame.y, 'ko', markersize=10)

                ax_side.set_xlim(0, len(self.frames))
                ax_side.set_ylim(0, max_alt)
                ax_side.grid(True, alpha=0.3)
                alt_history = [self.frames[i].alt for i in range(frame_idx + 1)]
                ax_side.plot(range(len(alt_history)), alt_history, color='#2980b9', linewidth=2)
                ax_side.plot(frame_idx, frame.alt, 'ro', markersize=8)

                ax_info.axis('off')
                info = f"T:{frame.time:.0f}s Alt:{frame.alt:.0f}m Climb:{frame.climb_rate:+.1f}m/s"
                ax_info.text(0.5, 0.5, info, ha='center', va='center', fontsize=10)

                canvas.draw()
                image = np.asarray(canvas.buffer_rgba())[:, :, :3]
                writer.append_data(image)

                if (render_idx + 1) % progress_interval == 0:
                    print(f"  Progress: {render_idx + 1}/{len(frame_indices)} ({(render_idx+1)/len(frame_indices)*100:.0f}%)")

        finally:
            writer.close()
            del fig, canvas

        print(f"Saved video to: {output_path}")
        return str(output_path)

    def _draw_glider(self, ax, x, y, heading, bank, scale=1000):
        """Draw a simple glider icon."""
        wingspan = scale
        length = scale * 0.6

        cos_h, sin_h = np.cos(heading), np.sin(heading)

        def transform(px, py):
            rx = px * cos_h - py * sin_h + x
            ry = px * sin_h + py * cos_h + y
            return rx, ry

        nose_t = transform(0, length/2)
        tail_t = transform(0, -length/2)
        ax.plot([tail_t[0], nose_t[0]], [tail_t[1], nose_t[1]], 'k-', linewidth=2)

        wl = transform(-wingspan/2, 0)
        wr = transform(wingspan/2, 0)
        ax.plot([wl[0], wr[0]], [wl[1], wr[1]], 'k-', linewidth=3)

        if abs(bank) > 0.1:
            if bank > 0:
                ax.plot(*wr, 'ro', markersize=4)
            else:
                ax.plot(*wl, 'ro', markersize=4)

    def render_legacy(
        self,
        filename: str = "flight.mp4",
        show_thermals: bool = True,
        trail_length: int = 100,
    ) -> str:
        """
        Legacy render method using matplotlib animation (slower but higher quality).

        Use render() for faster output.
        """
        if not self.frames:
            raise ValueError("No frames recorded. Call record_episode first.")

        # Create figure with two views
        fig = plt.figure(figsize=self.figsize, facecolor='white')

        ax_top = fig.add_axes([0.05, 0.1, 0.55, 0.8])
        ax_side = fig.add_axes([0.65, 0.55, 0.3, 0.35])
        ax_info = fig.add_axes([0.65, 0.1, 0.3, 0.35])
        ax_info.axis('off')

        xs = [f.x for f in self.frames]
        ys = [f.y for f in self.frames]
        alts = [f.alt for f in self.frames]

        x_margin = max(5000, (max(xs) - min(xs)) * 0.1)
        y_margin = max(5000, (max(ys) - min(ys)) * 0.1)

        x_min, x_max = min(xs) - x_margin, max(xs) + x_margin
        y_min, y_max = min(ys) - y_margin, max(ys) + y_margin

        for wp in self.waypoints:
            x_min = min(x_min, wp['x'] - 5000)
            x_max = max(x_max, wp['x'] + 5000)
            y_min = min(y_min, wp['y'] - 5000)
            y_max = max(y_max, wp['y'] + 5000)

        def init():
            ax_top.set_xlim(x_min, x_max)
            ax_top.set_ylim(y_min, y_max)
            ax_top.set_aspect('equal')
            ax_top.grid(True, alpha=0.3)
            ax_side.set_xlim(0, len(self.frames))
            ax_side.set_ylim(0, max(alts) * 1.2)
            ax_side.grid(True, alpha=0.3)
            return []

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

            if show_thermals:
                for thermal in self.thermals:
                    alpha = min(thermal['strength'] / 2.0, 0.5)
                    circle = Circle((thermal['x'], thermal['y']),
                                   thermal['radius'],
                                   facecolor='orange', alpha=alpha,
                                   edgecolor='darkorange', linewidth=1)
                    ax_top.add_patch(circle)

            for wp in self.waypoints:
                color = 'green' if wp['name'] == 'Start' else 'red' if wp['name'] == 'Finish' else 'blue'
                circle = Circle((wp['x'], wp['y']), wp['radius'],
                               facecolor='none', edgecolor=color,
                               linewidth=2, linestyle='--')
                ax_top.add_patch(circle)
                ax_top.text(wp['x'], wp['y'] + wp['radius'] + 1000,
                           wp['name'], ha='center', fontsize=8)

            start_idx = max(0, frame_idx - trail_length)
            trail_x = [self.trajectory[i][0] for i in range(start_idx, frame_idx + 1)]
            trail_y = [self.trajectory[i][1] for i in range(start_idx, frame_idx + 1)]

            if len(trail_x) > 1:
                ax_top.plot(trail_x, trail_y, color='#3498db', linewidth=2, alpha=0.7)

            self._draw_glider(ax_top, frame.x, frame.y, frame.heading, frame.bank,
                             scale=(x_max - x_min) / 30)

            ax_side.set_xlim(0, len(self.frames))
            ax_side.set_ylim(0, max(alts) * 1.2)
            ax_side.set_xlabel('Time (s)')
            ax_side.set_ylabel('Altitude (m)')
            ax_side.set_title('Altitude Profile', fontweight='bold')
            ax_side.grid(True, alpha=0.3)

            alt_history = [self.frames[i].alt for i in range(frame_idx + 1)]
            ax_side.fill_between(range(len(alt_history)), alt_history,
                                alpha=0.3, color='#3498db')
            ax_side.plot(range(len(alt_history)), alt_history,
                        color='#2980b9', linewidth=2)
            ax_side.plot(frame_idx, frame.alt, 'ro', markersize=8)
            ax_side.axhline(y=150, color='red', linestyle='--', alpha=0.5)

            ax_info.axis('off')
            status = "COMPLETED" if frame.task_finished else "IN PROGRESS" if frame.task_started else "NOT STARTED"
            info_text = f"Time: {frame.time:.0f}s | Alt: {frame.alt:.0f}m | Status: {status}"
            ax_info.text(0.5, 0.5, info_text, ha='center', va='center', fontsize=11)

            return []

        print(f"Rendering {len(self.frames)} frames (legacy mode)...")
        anim = animation.FuncAnimation(
            fig, animate, init_func=init,
            frames=len(self.frames),
            interval=1000/self.fps,
            blit=False,
        )

        output_path = self.output_dir / filename

        try:
            if HAS_FFMPEG and FFMPEG_PATH:
                plt.rcParams['animation.ffmpeg_path'] = FFMPEG_PATH
            writer = animation.FFMpegWriter(fps=self.fps, bitrate=2000)
            anim.save(str(output_path), writer=writer, dpi=self.dpi)
        except Exception as e:
            print(f"FFmpeg failed: {e}, trying GIF...")
            output_path = output_path.with_suffix('.gif')
            writer = animation.PillowWriter(fps=self.fps)
            anim.save(str(output_path), writer=writer, dpi=self.dpi//2)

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
