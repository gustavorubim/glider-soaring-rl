"""
Training diagnostics and visualization.

Creates plots for IL and PPO training analysis.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Circle, FancyArrowPatch
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    from tensorboard.backend.event_processing import event_accumulator
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False


class DiagnosticsPlotter:
    """
    Generate training diagnostic plots for IL and PPO.

    Creates comprehensive visualizations of:
    - Loss curves
    - Action distributions
    - Reward progression
    - Policy behavior analysis
    """

    def __init__(
        self,
        output_dir: str = "plots",
        figsize: Tuple[int, int] = (12, 8),
        style: str = "seaborn-v0_8-whitegrid",
    ):
        """
        Initialize diagnostics plotter.

        Args:
            output_dir: Directory for saving plots
            figsize: Default figure size
            style: Matplotlib style
        """
        if not HAS_MATPLOTLIB:
            raise ImportError("matplotlib required for diagnostics plotting")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figsize = figsize

        try:
            plt.style.use(style)
        except:
            pass  # Use default if style not available

    def plot_il_training(
        self,
        checkpoint_dir: str = "checkpoints/bc",
        tensorboard_dir: str = "tensorboard_logs/bc",
        save: bool = True,
    ) -> plt.Figure:
        """
        Plot IL/BC training diagnostics.

        Args:
            checkpoint_dir: Directory with BC checkpoints and results
            tensorboard_dir: Directory with TensorBoard logs
            save: Whether to save the figure

        Returns:
            Matplotlib figure
        """
        checkpoint_path = Path(checkpoint_dir)

        # Load results
        results_path = checkpoint_path / "results.json"
        if not results_path.exists():
            raise FileNotFoundError(f"Results not found: {results_path}")

        with open(results_path) as f:
            results = json.load(f)

        # Load TensorBoard data if available
        tb_data = {}
        tb_path = Path(tensorboard_dir)
        if tb_path.exists():
            tb_data = self._load_tensorboard_data(tb_path)

        # Create figure with subplots (3 rows for loss curves)
        fig = plt.figure(figsize=(16, 14))
        gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

        # Row 1: Loss curves
        ax_loss = fig.add_subplot(gs[0, :2])
        self._plot_il_loss_curves(ax_loss, tb_data)

        ax_lr = fig.add_subplot(gs[0, 2])
        self._plot_scalar(ax_lr, tb_data, 'train/learning_rate', 'Learning Rate', color='#9b59b6')

        # Row 2: Metrics and config
        ax_config = fig.add_subplot(gs[1, 0])
        self._plot_config_summary(ax_config, results)

        ax_metrics = fig.add_subplot(gs[1, 1])
        self._plot_test_metrics(ax_metrics, results.get('test_metrics', {}))

        ax_splits = fig.add_subplot(gs[1, 2])
        self._plot_split_stats(ax_splits, results.get('splits', {}))

        # Row 3: Architecture and summary
        ax_action = fig.add_subplot(gs[2, 0])
        self._plot_action_accuracy(ax_action, results.get('test_metrics', {}))

        ax_arch = fig.add_subplot(gs[2, 1])
        self._plot_architecture(ax_arch, results.get('args', {}))

        ax_summary = fig.add_subplot(gs[2, 2])
        self._plot_training_summary(ax_summary, results)

        fig.suptitle('Behavioral Cloning Training Diagnostics', fontsize=14, fontweight='bold')

        if save:
            save_path = self.output_dir / "il_diagnostics.png"
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved IL diagnostics to: {save_path}")

        return fig

    def _plot_il_loss_curves(self, ax: plt.Axes, tb_data: Dict):
        """Plot IL training and validation loss curves."""
        has_data = False

        if 'train/loss' in tb_data and tb_data['train/loss']:
            steps, values = zip(*tb_data['train/loss'])
            ax.plot(steps, values, color='#3498db', linewidth=1.5, label='Train Loss', alpha=0.7)
            has_data = True

        if 'val/loss' in tb_data and tb_data['val/loss']:
            steps, values = zip(*tb_data['val/loss'])
            ax.plot(steps, values, color='#e74c3c', linewidth=2, label='Val Loss')
            has_data = True

        if 'train/bank_loss' in tb_data and tb_data['train/bank_loss']:
            steps, values = zip(*tb_data['train/bank_loss'])
            ax.plot(steps, values, color='#2ecc71', linewidth=1, label='Bank Loss', alpha=0.5, linestyle='--')

        if 'train/pitch_loss' in tb_data and tb_data['train/pitch_loss']:
            steps, values = zip(*tb_data['train/pitch_loss'])
            ax.plot(steps, values, color='#f39c12', linewidth=1, label='Pitch Loss', alpha=0.5, linestyle='--')

        if has_data:
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title('Training Loss Curves', fontweight='bold')
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')
        else:
            ax.text(0.5, 0.5, 'No TensorBoard data available\nRun training with --tensorboard-log',
                   ha='center', va='center', fontsize=11)
            ax.set_title('Training Loss Curves', fontweight='bold')
            ax.axis('off')

    def _plot_config_summary(self, ax: plt.Axes, results: dict):
        """Plot training configuration as text."""
        ax.axis('off')
        ax.set_title('Training Configuration', fontweight='bold')

        args = results.get('args', {})
        config_text = [
            f"Database: {args.get('db', 'N/A')}",
            f"Sequence Length: {args.get('seq_len', 64)}",
            f"Stride: {args.get('stride', 16)}",
            f"Batch Size: {args.get('batch_size', 64)}",
            f"Learning Rate: {args.get('lr', 1e-4):.1e}",
            f"Epochs: {args.get('epochs', 100)}",
            f"Hidden Size: {args.get('hidden_size', 256)}",
            f"LSTM Layers: {args.get('num_layers', 2)}",
            f"Dropout: {args.get('dropout', 0.1)}",
        ]

        ax.text(0.1, 0.9, '\n'.join(config_text), transform=ax.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace')

    def _plot_test_metrics(self, ax: plt.Axes, metrics: dict):
        """Plot test metrics as horizontal bar chart."""
        if not metrics:
            ax.text(0.5, 0.5, 'No metrics available', ha='center', va='center')
            ax.axis('off')
            return

        # Select key metrics
        display_metrics = {
            'Action MSE': metrics.get('action_mse', 0) * 1000,  # Scale for visibility
            'Bank MSE': metrics.get('bank_mse', 0) * 1000,
            'Pitch MSE': metrics.get('pitch_mse', 0) * 1000,
            'Correlation': metrics.get('action_correlation', 0),
            'Smoothness': metrics.get('smoothness', 0),
        }

        names = list(display_metrics.keys())
        values = list(display_metrics.values())
        colors = ['#3498db', '#3498db', '#3498db', '#2ecc71', '#2ecc71']

        bars = ax.barh(names, values, color=colors, edgecolor='black', linewidth=0.5)
        ax.set_xlabel('Value')
        ax.set_title('Test Metrics', fontweight='bold')

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{val:.4f}', va='center', fontsize=9)

    def _plot_split_stats(self, ax: plt.Axes, splits: dict):
        """Plot data split statistics."""
        if not splits:
            ax.text(0.5, 0.5, 'No split info', ha='center', va='center')
            ax.axis('off')
            return

        labels = ['Train', 'Val', 'Test']
        sizes = [splits.get('train', 0), splits.get('val', 0), splits.get('test', 0)]
        colors = ['#3498db', '#f39c12', '#e74c3c']

        wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors,
                                          autopct='%1.0f%%', startangle=90)
        ax.set_title('Data Splits (Flights)', fontweight='bold')

    def _plot_action_accuracy(self, ax: plt.Axes, metrics: dict):
        """Plot action prediction accuracy visualization."""
        correlation = metrics.get('action_correlation', 0)

        # Create a correlation visualization
        theta = np.linspace(0, 2*np.pi, 100)
        r = correlation

        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect('equal')

        # Draw reference circles
        for radius in [0.25, 0.5, 0.75, 1.0]:
            circle = Circle((0, 0), radius, fill=False, linestyle='--',
                           color='gray', alpha=0.3)
            ax.add_patch(circle)

        # Draw correlation indicator
        color = '#2ecc71' if correlation > 0.9 else '#f39c12' if correlation > 0.7 else '#e74c3c'
        filled_circle = Circle((0, 0), correlation, fill=True, color=color, alpha=0.6)
        ax.add_patch(filled_circle)

        ax.text(0, 0, f'{correlation:.3f}', ha='center', va='center',
               fontsize=20, fontweight='bold')
        ax.set_title('Action Correlation', fontweight='bold')
        ax.axis('off')

    def _plot_architecture(self, ax: plt.Axes, args: dict):
        """Visualize model architecture."""
        ax.axis('off')
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_title('Model Architecture', fontweight='bold')

        # Draw blocks
        blocks = [
            (1, 8, 2, 1.2, 'Input\n12D State', '#ecf0f1'),
            (1, 6, 2, 1.2, 'Encoder\n128D', '#3498db'),
            (1, 4, 2, 1.2, f'LSTM\n{args.get("hidden_size", 256)}D', '#9b59b6'),
            (1, 2, 2, 1.2, 'Decoder\n128D', '#3498db'),
            (1, 0, 2, 1.2, 'Output\n2D Action', '#2ecc71'),
        ]

        for x, y, w, h, label, color in blocks:
            rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='black')
            ax.add_patch(rect)
            ax.text(x + w/2, y + h/2, label, ha='center', va='center', fontsize=8)

        # Draw arrows
        for i in range(4):
            ax.annotate('', xy=(2, blocks[i+1][1] + blocks[i+1][3]),
                       xytext=(2, blocks[i][1]),
                       arrowprops=dict(arrowstyle='->', color='black'))

    def _plot_training_summary(self, ax: plt.Axes, results: dict):
        """Plot training summary statistics."""
        ax.axis('off')
        ax.set_title('Training Summary', fontweight='bold')

        best_val_loss = results.get('best_val_loss', 'N/A')
        test_metrics = results.get('test_metrics', {})

        summary_text = [
            f"Best Val Loss: {best_val_loss:.6f}" if isinstance(best_val_loss, float) else f"Best Val Loss: {best_val_loss}",
            "",
            "Test Results:",
            f"  Action MSE: {test_metrics.get('action_mse', 0):.6f}",
            f"  Bank MSE: {test_metrics.get('bank_mse', 0):.6f}",
            f"  Pitch MSE: {test_metrics.get('pitch_mse', 0):.6f}",
            f"  MAE: {test_metrics.get('action_mae', 0):.6f}",
            f"  Correlation: {test_metrics.get('action_correlation', 0):.4f}",
            f"  Smoothness: {test_metrics.get('smoothness', 0):.4f}",
        ]

        ax.text(0.1, 0.9, '\n'.join(summary_text), transform=ax.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace')

    def plot_ppo_training(
        self,
        tensorboard_dir: str = "tensorboard_logs/ppo",
        checkpoint_dir: str = "checkpoints/ppo",
        save: bool = True,
    ) -> plt.Figure:
        """
        Plot PPO training diagnostics from TensorBoard logs.

        Args:
            tensorboard_dir: Directory with TensorBoard event files
            checkpoint_dir: Directory with PPO checkpoints
            save: Whether to save the figure

        Returns:
            Matplotlib figure
        """
        # Find latest run directory
        tb_path = Path(tensorboard_dir)
        if not tb_path.exists():
            raise FileNotFoundError(f"TensorBoard logs not found: {tb_path}")

        run_dirs = sorted(tb_path.glob("*PPO_*"), key=lambda p: p.stat().st_mtime)
        if not run_dirs:
            raise FileNotFoundError(f"No PPO runs found in: {tb_path}")

        latest_run = run_dirs[-1]

        # Load TensorBoard data
        data = self._load_tensorboard_data(latest_run)

        # Create figure
        fig = plt.figure(figsize=(16, 12))
        gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

        # 1. Reward curve
        ax_reward = fig.add_subplot(gs[0, 0])
        self._plot_scalar(ax_reward, data, 'rollout/ep_rew_mean',
                         'Episode Reward', color='#2ecc71')

        # 2. Episode length
        ax_length = fig.add_subplot(gs[0, 1])
        self._plot_scalar(ax_length, data, 'rollout/ep_len_mean',
                         'Episode Length', color='#3498db')

        # 3. Policy loss
        ax_policy = fig.add_subplot(gs[0, 2])
        self._plot_scalar(ax_policy, data, 'train/policy_gradient_loss',
                         'Policy Loss', color='#e74c3c')

        # 4. Value loss
        ax_value = fig.add_subplot(gs[1, 0])
        self._plot_scalar(ax_value, data, 'train/value_loss',
                         'Value Loss', color='#9b59b6')

        # 5. Entropy
        ax_entropy = fig.add_subplot(gs[1, 1])
        self._plot_scalar(ax_entropy, data, 'train/entropy_loss',
                         'Entropy', color='#f39c12')

        # 6. KL divergence
        ax_kl = fig.add_subplot(gs[1, 2])
        self._plot_scalar(ax_kl, data, 'train/approx_kl',
                         'KL Divergence', color='#1abc9c')

        # 7. Learning rate
        ax_lr = fig.add_subplot(gs[2, 0])
        self._plot_scalar(ax_lr, data, 'train/learning_rate',
                         'Learning Rate', color='#34495e')

        # 8. Clip fraction
        ax_clip = fig.add_subplot(gs[2, 1])
        self._plot_scalar(ax_clip, data, 'train/clip_fraction',
                         'Clip Fraction', color='#e67e22')

        # 9. Explained variance
        ax_var = fig.add_subplot(gs[2, 2])
        self._plot_scalar(ax_var, data, 'train/explained_variance',
                         'Explained Variance', color='#27ae60')

        fig.suptitle('PPO Training Diagnostics', fontsize=14, fontweight='bold')

        if save:
            save_path = self.output_dir / "ppo_diagnostics.png"
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved PPO diagnostics to: {save_path}")

        return fig

    def _load_tensorboard_data(self, run_dir: Path) -> Dict[str, List]:
        """Load data from TensorBoard event files."""
        if not HAS_TENSORBOARD:
            # Fallback: try to find eval_logs
            eval_path = run_dir.parent.parent / "checkpoints/ppo/eval_logs/evaluations.npz"
            if eval_path.exists():
                data = np.load(eval_path)
                return {
                    'eval/mean_reward': [(i, r) for i, r in enumerate(data.get('results', [[]])[0])],
                }
            return {}

        ea = event_accumulator.EventAccumulator(str(run_dir))
        ea.Reload()

        data = {}
        for tag in ea.Tags().get('scalars', []):
            events = ea.Scalars(tag)
            data[tag] = [(e.step, e.value) for e in events]

        return data

    def _plot_scalar(
        self,
        ax: plt.Axes,
        data: Dict,
        key: str,
        title: str,
        color: str = '#3498db',
    ):
        """Plot a scalar time series."""
        if key not in data or not data[key]:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            ax.set_title(title)
            return

        steps, values = zip(*data[key])
        ax.plot(steps, values, color=color, linewidth=1.5)
        ax.set_xlabel('Steps')
        ax.set_title(title, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add smoothed line if enough data
        if len(values) > 10:
            window = min(len(values) // 5, 50)
            smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
            smooth_steps = steps[window-1:]
            ax.plot(smooth_steps, smoothed, color='black', linewidth=2, alpha=0.7, linestyle='--')

    def plot_comparison(
        self,
        bc_dir: str = "checkpoints/bc",
        ppo_dir: str = "checkpoints/ppo",
        save: bool = True,
    ) -> plt.Figure:
        """
        Plot IL vs PPO comparison.

        Args:
            bc_dir: BC checkpoint directory
            ppo_dir: PPO checkpoint directory
            save: Whether to save the figure

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # IL metrics
        ax_il = axes[0]
        try:
            with open(Path(bc_dir) / "results.json") as f:
                bc_results = json.load(f)
            metrics = bc_results.get('test_metrics', {})

            names = ['MSE', 'Correlation', 'Smoothness']
            values = [
                metrics.get('action_mse', 0) * 100,  # Scale for visibility
                metrics.get('action_correlation', 0),
                metrics.get('smoothness', 0),
            ]
            ax_il.bar(names, values, color=['#3498db', '#2ecc71', '#9b59b6'])
            ax_il.set_title('IL (Behavioral Cloning)', fontweight='bold')
            ax_il.set_ylabel('Value')
        except Exception as e:
            ax_il.text(0.5, 0.5, f'Error loading IL data:\n{e}', ha='center', va='center')

        # PPO training info
        ax_ppo = axes[1]
        try:
            with open(Path(ppo_dir) / "training_info.json") as f:
                ppo_info = json.load(f)

            info_text = [
                f"Total Timesteps: {ppo_info.get('total_timesteps', 'N/A'):,}",
                f"BC Initialized: {'Yes' if ppo_info.get('bc_checkpoint') else 'No'}",
                f"Hidden Size: {ppo_info.get('hidden_size', 256)}",
                f"LSTM Layers: {ppo_info.get('num_layers', 2)}",
            ]
            ax_ppo.text(0.1, 0.7, '\n'.join(info_text), transform=ax_ppo.transAxes,
                       fontsize=12, verticalalignment='top', fontfamily='monospace')
            ax_ppo.set_title('PPO Training', fontweight='bold')
            ax_ppo.axis('off')
        except Exception as e:
            ax_ppo.text(0.5, 0.5, f'Error loading PPO data:\n{e}', ha='center', va='center')
            ax_ppo.axis('off')

        fig.suptitle('IL vs PPO Comparison', fontsize=14, fontweight='bold')

        if save:
            save_path = self.output_dir / "comparison.png"
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved comparison to: {save_path}")

        return fig
