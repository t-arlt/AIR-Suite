"""Checkpoint and training-history persistence."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict

from air_core.model_state import strip_module_prefix


def checkpoint_paths(
    output_paths: Dict[str, str],
    network_name: str,
) -> Dict[str, str]:
    """Return all model-specific checkpoint and log paths."""
    checkpoint_root = os.path.join(
        output_paths["checkpoints"],
        network_name,
    )
    log_root = os.path.join(output_paths["logs"], network_name)
    os.makedirs(checkpoint_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)
    os.makedirs(output_paths["previews"], exist_ok=True)
    return {
        "latest": os.path.join(checkpoint_root, "latest_checkpoint.pt"),
        "best": os.path.join(checkpoint_root, "best_model.pt"),
        "history": os.path.join(log_root, "training_history.jsonl"),
        "preview": os.path.join(
            output_paths["previews"],
            f"{network_name}_validation_preview.png",
        ),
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
        "best_validation": float("inf"),
        "last_validation": float("inf"),
        "history": {
            "train": [],
            "validation": [],
            "psnr": [],
            "ssim": [],
            "mae": [],
            "edge_error": [],
            "gradient_error": [],
            "mask_dice": [],
        },
        "loaded_at": datetime.now().isoformat(timespec="seconds"),
    }
