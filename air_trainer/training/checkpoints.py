"""Checkpoint and training-history persistence."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict

from air_core.model_state import strip_module_prefix


def checkpoint_paths(
    output_paths: Dict[str, str],
    candidate_name: str,
    legacy_network_name: str = "",
) -> Dict[str, str]:
    """Return candidate-specific checkpoint and log paths.

    AIR Suite v1.3.1 stores each CNN/loss combination independently. The
    optional legacy network name identifies the v1.2.0 location that may be
    used once when no candidate checkpoint exists yet.
    """
    checkpoint_root = os.path.join(
        output_paths["checkpoints"],
        candidate_name,
    )
    log_root = os.path.join(output_paths["logs"], candidate_name)
    os.makedirs(checkpoint_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)
    os.makedirs(output_paths["previews"], exist_ok=True)
    legacy_latest = ""
    legacy_best = ""
    if legacy_network_name and legacy_network_name != candidate_name:
        legacy_root = os.path.join(
            output_paths["checkpoints"],
            legacy_network_name,
        )
        legacy_latest = os.path.join(legacy_root, "latest_checkpoint.pt")
        legacy_best = os.path.join(legacy_root, "best_model.pt")
    return {
        "root": checkpoint_root,
        "latest": os.path.join(checkpoint_root, "latest_checkpoint.pt"),
        "best": os.path.join(checkpoint_root, "best_model.pt"),
        "history": os.path.join(log_root, "training_history.jsonl"),
        "preview": os.path.join(
            output_paths["previews"],
            f"{candidate_name}_validation_preview.png",
        ),
        "legacy_latest": legacy_latest,
        "legacy_best": legacy_best,
    }


def atomic_torch_save(torch_module: Any, data: Dict[str, Any], path: str) -> None:
    """Atomically write one torch checkpoint."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = f"{path}.tmp"
    torch_module.save(data, temporary)
    os.replace(temporary, path)


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    """Append one JSON object as a line."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def new_training_state() -> Dict[str, Any]:
    """Return the default resumable training state."""
    return {
        "epoch": 0,
        "samples_seen": 0,
        "optimizer_steps": 0,
        "training_time_seconds": 0.0,
        "best_validation": float("inf"),
        "last_validation": float("inf"),
        "batch_control_state": {},
        "history": {
            "train": [],
            "validation": [],
            "psnr": [],
            "ssim": [],
            "mae": [],
            "edge_error": [],
            "gradient_error": [],
            "mask_dice": [],
            "samples_seen": [],
            "optimizer_steps": [],
            "batch_per_gpu": [],
            "samples_per_second": [],
            "gpu_utilization": [],
            "vram_peak": [],
        },
        "loaded_at": datetime.now().isoformat(timespec="seconds"),
    }
