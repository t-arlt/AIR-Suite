"""Preview and batch-summary figures for AIR Inference Studio."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


def _display_limits(array: np.ndarray) -> tuple[float, float]:
    work = np.asarray(array, dtype=np.float32)
    finite = work[np.isfinite(work)]
    if not finite.size:
        return 0.0, 1.0
    low = float(np.percentile(finite, 0.5))
    high = float(np.percentile(finite, 99.5))
    if high <= low:
        low = float(np.min(finite))
        high = float(np.max(finite))
    if high <= low:
        high = low + 1.0
    return low, high


def save_preview(
    input_array: np.ndarray,
    restored_array: np.ndarray,
    confidence: np.ndarray,
    output_path: str,
    title: str,
    task: str,
    configuration: Dict[str, Any],
) -> None:
    """Save input, restored, confidence and correction views."""
    preview = configuration["preview"]
    font_size = max(8, int(preview.get("title_font_size", 18)))
    cmap = str(preview.get("heatmap_colormap", "jet"))
    alpha = float(np.clip(preview.get("heatmap_alpha", 0.42), 0.0, 1.0))
    input_plane = (
        input_array[input_array.shape[0] // 2]
        if input_array.ndim == 3
        else input_array
    )
    restored_plane = (
        restored_array[restored_array.shape[0] // 2]
        if restored_array.ndim == 3
        else restored_array
    )
    confidence_plane = (
        confidence[confidence.shape[0] // 2]
        if confidence.ndim == 3
        else confidence
    )
    low, high = _display_limits(input_plane)
    correction = np.asarray(restored_plane, dtype=np.float32) - np.asarray(
        input_plane,
        dtype=np.float32,
    )
    correction_limit = float(np.percentile(np.abs(correction), 99.0))
    correction_limit = max(correction_limit, 1e-6)
    figure = plt.figure(figsize=(18, 5), dpi=120)
    axes = [figure.add_subplot(1, 4, index) for index in range(1, 5)]
    axes[0].imshow(input_plane, cmap="gray", vmin=low, vmax=high)
    axes[0].set_title("Input", fontsize=font_size, fontweight="bold")
    axes[1].imshow(restored_plane, cmap="gray", vmin=low, vmax=high)
    axes[1].set_title("Restored", fontsize=font_size, fontweight="bold")
    axes[2].imshow(restored_plane, cmap="gray", vmin=low, vmax=high)
    overlay = axes[2].imshow(
        confidence_plane,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        alpha=alpha,
    )
    axes[2].set_title(
        "Network confidence",
        fontsize=font_size,
        fontweight="bold",
    )
    figure.colorbar(overlay, ax=axes[2], fraction=0.046, pad=0.04)
    difference = axes[3].imshow(
        correction,
        cmap="coolwarm",
        vmin=-correction_limit,
        vmax=correction_limit,
    )
    axes[3].set_title("Restoration delta", fontsize=font_size, fontweight="bold")
    figure.colorbar(difference, ax=axes[3], fraction=0.046, pad=0.04)
    for axis in axes:
        axis.axis("off")
    figure.suptitle(
        f"{title} · {task.replace('_', ' ').title()}",
        fontsize=font_size + 2,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def save_summary_graphs(
<<<<<<< HEAD
    rows: List[Dict[str, Any]],
    output_path: str,
) -> None:
    """Save processing-time and no-reference quality summaries."""
    successful = [row for row in rows if row.get("status") == "processed"]
    if not successful:
        return
    times = np.asarray(
        [float(row.get("processing_seconds", 0.0)) for row in successful]
    )
    confidence = np.asarray(
        [float(row.get("confidence_mean", 0.0)) for row in successful]
    )
    corrections = np.asarray(
        [
            float(row.get("correction_mae_normalized", 0.0))
            for row in successful
        ]
    )
    edge_ratio = np.asarray(
        [float(row.get("edge_retention_ratio", 0.0)) for row in successful]
    )
    indices = np.arange(1, len(successful) + 1)
    figure = plt.figure(figsize=(12, 8), dpi=140)
    axis_time = figure.add_subplot(2, 2, 1)
    axis_time.plot(indices, times, marker="o", linewidth=1.2)
    axis_time.set_title("Processing time per image")
    axis_time.set_xlabel("Image index")
    axis_time.set_ylabel("Seconds")
    axis_time.grid(True, alpha=0.3)

    axis_confidence = figure.add_subplot(2, 2, 2)
    axis_confidence.plot(indices, confidence, marker="o", linewidth=1.2)
    axis_confidence.set_ylim(0.0, 1.0)
    axis_confidence.set_title("Mean network confidence")
    axis_confidence.set_xlabel("Image index")
    axis_confidence.grid(True, alpha=0.3)

    axis_correction = figure.add_subplot(2, 2, 3)
    axis_correction.hist(corrections, bins=min(20, max(5, len(corrections))))
    axis_correction.set_title("Normalized correction magnitude")
    axis_correction.set_xlabel("Mean absolute correction")
    axis_correction.set_ylabel("Images")
    axis_correction.grid(True, alpha=0.3)

    axis_edge = figure.add_subplot(2, 2, 4)
    axis_edge.axhline(1.0, linewidth=1.0, linestyle="--")
    axis_edge.plot(indices, edge_ratio, marker="o", linewidth=1.2)
    axis_edge.set_title("Edge-retention ratio")
    axis_edge.set_xlabel("Image index")
    axis_edge.grid(True, alpha=0.3)

=======
    rows: Any,
    output_path: str,
) -> None:
    """Plot bounded-memory summary statistics from append-only CSV."""
    import csv

    if isinstance(rows, (str, os.PathLike)):
        csv_path = os.fspath(rows)
        if not os.path.isfile(csv_path):
            return
        with open(csv_path, newline="", encoding="utf-8") as handle:
            count = sum(
                row.get("status") == "processed"
                for row in csv.DictReader(handle)
            )
        if count == 0:
            return
        points = min(1024, count)
        buckets = np.zeros((points, 4), dtype=np.float64)
        sizes = np.zeros(points, dtype=np.int64)
        fieldnames = (
            "processing_seconds", "confidence_mean",
            "correction_mae_normalized", "edge_retention_ratio",
        )
        seen = 0
        with open(csv_path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") != "processed":
                    continue
                index = min(points - 1, seen * points // count)
                for col, key in enumerate(fieldnames):
                    try:
                        value = float(row.get(key, 0.0))
                    except (ValueError, TypeError):
                        value = 0.0
                    if np.isfinite(value):
                        buckets[index, col] += value
                sizes[index] += 1
                seen += 1
        averages = buckets / np.maximum(sizes[:, None], 1)
        indices = np.arange(1, points + 1) * (count / points)
        times, confidence, corrections, edge_ratio = averages.T
    else:
        successful = [
            row for row in rows if row.get("status") == "processed"
        ]
        if not successful:
            return
        indices = np.arange(1, len(successful) + 1)
        times = np.array([
            float(row.get("processing_seconds", 0.0))
            for row in successful
        ])
        confidence = np.array([
            float(row.get("confidence_mean", 0.0))
            for row in successful
        ])
        corrections = np.array([
            float(row.get("correction_mae_normalized", 0.0))
            for row in successful
        ])
        edge_ratio = np.array([
            float(row.get("edge_retention_ratio", 0.0))
            for row in successful
        ])
    figure = plt.figure(figsize=(12, 8), dpi=140)
    axis = figure.add_subplot(2, 2, 1)
    axis.plot(indices, times, linewidth=1.2)
    axis.set_title("Processing time per image (binned for long runs)")
    axis.set_xlabel("Image index")
    axis.set_ylabel("Seconds")
    axis.grid(True, alpha=0.3)
    axis = figure.add_subplot(2, 2, 2)
    axis.plot(indices, confidence, linewidth=1.2)
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Mean network confidence")
    axis.set_xlabel("Image index")
    axis.grid(True, alpha=0.3)
    axis = figure.add_subplot(2, 2, 3)
    axis.hist(corrections, bins=20, weights=np.ones(len(corrections)))
    axis.set_title("Normalized correction magnitude")
    axis.set_xlabel("Mean absolute correction")
    axis.set_ylabel("Binned observations")
    axis.grid(True, alpha=0.3)
    axis = figure.add_subplot(2, 2, 4)
    axis.axhline(1.0, linewidth=1.0, linestyle="--")
    axis.plot(indices, edge_ratio, linewidth=1.2)
    axis.set_title("Edge-retention ratio")
    axis.set_xlabel("Image index")
    axis.grid(True, alpha=0.3)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    figure.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    figure.savefig(output_path)
    plt.close(figure)


def save_model_ranking_graph(
    model_rows: List[Dict[str, Any]],
    output_path: str,
    task: Optional[str] = None,
) -> None:
    """Save selection score and validation loss for discovered models."""
    rows = [
        row
        for row in model_rows
        if task in (None, "all", row.get("task"))
    ]
    if not rows:
        return
    rows = sorted(
        rows,
        key=lambda item: (
            -float(item.get("selection_score", 0.0)),
            float(item.get("validation_loss", np.inf)),
        ),
    )[:20]
    labels = [
        f"{row.get('network_display_name', row.get('network_name'))} "
        f"(ep {row.get('epoch', 0)})"
        for row in rows
    ]
    scores = [float(row.get("selection_score", 0.0)) for row in rows]
    losses = [
        float(row.get("validation_loss", np.nan))
        for row in rows
    ]
    figure_height = max(4.0, 0.42 * len(rows) + 1.8)
    figure = plt.figure(figsize=(13, figure_height), dpi=140)
    score_axis = figure.add_subplot(1, 2, 1)
    loss_axis = figure.add_subplot(1, 2, 2)
    y_positions = np.arange(len(rows))
    score_axis.barh(y_positions, scores)
    score_axis.set_yticks(y_positions, labels)
    score_axis.invert_yaxis()
    score_axis.set_xlim(0.0, 1.0)
    score_axis.set_xlabel("Selection score")
    profile = str(rows[0].get("selection_profile", "general"))
    score_axis.set_title(f"Selection profile: {profile}")
    score_axis.grid(axis="x", alpha=0.3)

    finite = np.isfinite(np.asarray(losses, dtype=np.float64))
    if np.any(finite):
        loss_axis.barh(y_positions[finite], np.asarray(losses)[finite])
    loss_axis.set_yticks(y_positions, ["" for _row in rows])
    loss_axis.invert_yaxis()
    loss_axis.set_xlabel("Best validation loss")
    loss_axis.set_title("Training validation metric")
    loss_axis.grid(axis="x", alpha=0.3)
    figure.suptitle("AIR Trainer model comparison", fontweight="bold")
    figure.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    figure.savefig(output_path)
    plt.close(figure)
