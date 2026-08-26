"""CSV persistence for fair cross-network and performance analysis."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict

CSV_FIELDS = [
    "time",
    "round",
    "task",
    "candidate_id",
    "candidate_display_name",
    "network",
    "network_display_name",
    "loss",
    "loss_display_name",
    "epoch",
    "dataset_images",
    "epochs_in_round",
    "new_series_target",
    "difficulty",
    "patch_size",
    "base_channels",
    "batch_per_gpu",
    "next_batch_per_gpu",
    "batch_adjustment_reason",
    "gpu_count",
    "total_batch",
    "samples_per_epoch_target",
    "samples_per_candidate_target",
    "samples_seen_before_round",
    "target_samples_seen",
    "samples_seen_epoch",
    "samples_seen_total",
    "optimizer_steps_epoch",
    "optimizer_steps_total",
    "samples_per_second",
    "peak_vram_percent",
    "effective_vram_peak_percent",
    "gpu_utilization_mean",
    "gpu_utilization_min",
    "gpu_utilization_max",
    "vram_used_mean_percent",
    "vram_used_peak_percent",
    "cpu_utilization_mean",
    "ram_utilization_mean",
    "data_loading_time",
    "cpu_transform_time",
    "h2d_transfer_time",
    "forward_time",
    "backward_time",
    "optimizer_time",
    "idle_wait_time",
    "train_time",
    "validation_time",
    "epoch_wall_time",
    "data_loader_queue_depth_mean",
    "data_loader_queue_depth_peak",
    "producer_queue_depth_mean",
    "producer_queue_depth_peak",
    "learning_rate",
    "weight_decay",
    "mask_loss_scale",
    "image_loss_scale",
    "detail_loss_scale",
    "augmentation_strength",
    "train_loss",
    "validation_loss",
    "psnr",
    "ssim",
    "mae",
    "edge_error",
    "gradient_error",
    "mask_dice",
    "hyperparameters_json",
    "performance_json",
]


def csv_overview_path(output_paths: Dict[str, str]) -> str:
    """Return the task-level CSV overview path."""
    return os.path.join(output_paths["logs"], "training_overview.csv")


def append_training_overview(
    output_paths: Dict[str, str],
    record: Dict[str, Any],
) -> None:
    """Append one epoch row, creating a stable header when required."""
    path = csv_overview_path(output_paths)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hyperparameters = record.get("hyperparameters", {})
    performance = record.get("performance", {})
    row = {field: record.get(field, "") for field in CSV_FIELDS}
    if isinstance(hyperparameters, dict):
        for key in (
            "learning_rate",
            "weight_decay",
            "mask_loss_scale",
            "image_loss_scale",
            "detail_loss_scale",
            "augmentation_strength",
        ):
            row[key] = hyperparameters.get(key, row.get(key, ""))
        row["hyperparameters_json"] = json.dumps(
            hyperparameters,
            ensure_ascii=False,
            sort_keys=True,
        )
    if isinstance(performance, dict):
        for key in performance:
            if key in row:
                row[key] = performance[key]
        row["performance_json"] = json.dumps(
            performance,
            ensure_ascii=False,
            sort_keys=True,
        )
    needs_header = not os.path.isfile(path) or os.path.getsize(path) == 0
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
