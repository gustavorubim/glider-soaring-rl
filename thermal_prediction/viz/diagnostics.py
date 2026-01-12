"""
Diagnostic visualizations for thermal prediction.

Generates comparison plots, metrics visualizations, and analysis figures.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def generate_heatmap_comparison(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    grid_info: dict,
    title: str = "",
    output_path: Optional[str] = None,
) -> None:
    """
    Generate side-by-side comparison of prediction and ground truth.

    Args:
        prediction: Predicted heatmap (H, W)
        ground_truth: Ground truth heatmap (H, W)
        grid_info: Grid configuration dict
        title: Plot title
        output_path: Optional path to save figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # Custom colormap
    colors_pred = ["#FFFF00", "#FFA500", "#FF4500", "#FF0000"]
    cmap_pred = LinearSegmentedColormap.from_list("thermal", colors_pred)

    extent = [
        grid_info["lon_min"], grid_info["lon_max"],
        grid_info["lat_min"], grid_info["lat_max"],
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Ground truth
    ax1 = axes[0]
    im1 = ax1.imshow(ground_truth, origin="lower", extent=extent, cmap="Greens", vmin=0, vmax=1)
    ax1.set_title("Ground Truth")
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    plt.colorbar(im1, ax=ax1, shrink=0.8)

    # Prediction
    ax2 = axes[1]
    im2 = ax2.imshow(prediction, origin="lower", extent=extent, cmap=cmap_pred, vmin=0, vmax=1)
    ax2.set_title(f"Prediction (max={prediction.max():.2f})")
    ax2.set_xlabel("Longitude")
    plt.colorbar(im2, ax=ax2, shrink=0.8)

    # Overlay
    ax3 = axes[2]
    ax3.imshow(prediction, origin="lower", extent=extent, cmap=cmap_pred, alpha=0.7, vmin=0, vmax=1)
    if ground_truth.max() > 0:
        ax3.contour(ground_truth, levels=[0.5], origin="lower", extent=extent,
                   colors=["lime"], linewidths=2)
    ax3.set_title("Overlay (green=truth)")
    ax3.set_xlabel("Longitude")

    if title:
        plt.suptitle(title, fontsize=14)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def generate_metrics_bar_chart(
    metrics: Dict[str, float],
    output_path: Optional[str] = None,
) -> None:
    """
    Generate bar chart of evaluation metrics.

    Args:
        metrics: Dictionary of metric name -> value
        output_path: Optional path to save figure
    """
    import matplotlib.pyplot as plt

    metric_names = ["precision", "recall", "f1", "iou"]
    values = [metrics.get(m, 0) for m in metric_names]
    colors = ["#2ecc71", "#3498db", "#9b59b6", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(metric_names, values, color=colors)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Metrics")

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f"{val:.3f}", ha="center", va="bottom", fontsize=12)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def generate_confusion_matrix_plot(
    metrics: Dict[str, float],
    output_path: Optional[str] = None,
) -> None:
    """
    Generate confusion matrix visualization.

    Args:
        metrics: Dictionary with tp, fp, fn, tn values
        output_path: Optional path to save figure
    """
    import matplotlib.pyplot as plt

    tp = metrics.get("tp", 0)
    fp = metrics.get("fp", 0)
    fn = metrics.get("fn", 0)
    tn = metrics.get("tn", 0)

    confusion = np.array([[tn, fp], [fn, tp]])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: No", "Predicted: Yes"])
    ax.set_yticklabels(["Actual: No", "Actual: Yes"])
    ax.set_title("Confusion Matrix")

    for i in range(2):
        for j in range(2):
            color = "white" if confusion[i, j] > confusion.max()/2 else "black"
            ax.text(j, i, f"{confusion[i, j]:,.0f}",
                   ha="center", va="center", color=color, fontsize=14)

    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def generate_training_curves(
    history: Dict[str, List[float]],
    output_path: Optional[str] = None,
) -> None:
    """
    Generate training and validation loss curves.

    Args:
        history: Dictionary with train_loss and val_loss lists
        output_path: Optional path to save figure
    """
    import matplotlib.pyplot as plt

    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    lr = history.get("learning_rate", [])

    n_plots = 2 if lr else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))

    if n_plots == 1:
        axes = [axes]

    # Loss curves
    ax1 = axes[0]
    epochs = range(1, len(train_loss) + 1)
    ax1.plot(epochs, train_loss, "b-", label="Train Loss")
    ax1.plot(epochs, val_loss, "r-", label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training and Validation Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Learning rate
    if lr and n_plots > 1:
        ax2 = axes[1]
        ax2.plot(epochs, lr, "g-")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Learning Rate")
        ax2.set_title("Learning Rate Schedule")
        ax2.set_yscale("log")
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def generate_full_diagnostics(
    checkpoint_dir: str,
    output_dir: str,
) -> None:
    """
    Generate all diagnostic plots from training results.

    Args:
        checkpoint_dir: Directory containing training results
        output_dir: Output directory for plots
    """
    import matplotlib.pyplot as plt

    checkpoint_path = Path(checkpoint_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load results
    results_file = checkpoint_path / "training_results.json"
    if not results_file.exists():
        print(f"No results file found at {results_file}")
        return

    with open(results_file) as f:
        results = json.load(f)

    # Generate metrics bar chart
    if "test_metrics" in results:
        generate_metrics_bar_chart(
            results["test_metrics"],
            str(output_path / "metrics.png"),
        )

    # Generate confusion matrix
    if "test_metrics" in results:
        generate_confusion_matrix_plot(
            results["test_metrics"],
            str(output_path / "confusion_matrix.png"),
        )

    # Load full results for training curves
    full_results = checkpoint_path / "results.json"
    if full_results.exists():
        with open(full_results) as f:
            history_data = json.load(f)
        if "history" in history_data:
            generate_training_curves(
                history_data["history"],
                str(output_path / "training_curves.png"),
            )

    print(f"Diagnostics saved to: {output_path}")


def compute_spatial_metrics(
    predictions: np.ndarray,
    ground_truths: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute spatial overlap metrics for batch of predictions.

    Args:
        predictions: Predicted heatmaps (N, H, W)
        ground_truths: Ground truth heatmaps (N, H, W)
        threshold: Threshold for binary conversion

    Returns:
        Dictionary of metrics
    """
    pred_binary = (predictions > threshold).astype(float)
    gt_binary = (ground_truths > threshold).astype(float)

    # Per-sample metrics
    intersection = np.sum(pred_binary * gt_binary, axis=(1, 2))
    pred_sum = np.sum(pred_binary, axis=(1, 2))
    gt_sum = np.sum(gt_binary, axis=(1, 2))
    union = pred_sum + gt_sum - intersection

    # IoU per sample (handling division by zero)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, intersection / union, 0)

    # Dice coefficient
    with np.errstate(divide="ignore", invalid="ignore"):
        dice = np.where(
            (pred_sum + gt_sum) > 0,
            2 * intersection / (pred_sum + gt_sum),
            0
        )

    return {
        "mean_iou": float(np.mean(iou)),
        "std_iou": float(np.std(iou)),
        "mean_dice": float(np.mean(dice)),
        "std_dice": float(np.std(dice)),
        "mean_pred_coverage": float(np.mean(pred_sum / (predictions.shape[1] * predictions.shape[2]))),
        "mean_gt_coverage": float(np.mean(gt_sum / (predictions.shape[1] * predictions.shape[2]))),
    }
