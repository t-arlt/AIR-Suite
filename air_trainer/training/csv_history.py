"""CSV persistence for compact cross-network training analysis."""

from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict

CSV_FIELDS = [
    "time",
    "round",
    "task",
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
    "gpu_count",
    "total_batch",
    "peak_vram_percent",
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
    needs_header = not os.path.isfile(path) or os.path.getsize(path) == 0
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
