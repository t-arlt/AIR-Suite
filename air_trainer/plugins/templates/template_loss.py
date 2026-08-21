# -*- coding: utf-8 -*-
"""Copy this file to loss_<name>.py and implement the objective."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "example_loss",
    "display_name": "Example restoration loss",
    "version": "1.0",
    "tasks": ["denoising", "motion_artifact", "ring_artifact"],
    "description": "Short explanation shown in the loss selector.",
}


def get_default_parameters() -> Dict[str, Any]:
    """Return JSON-compatible parameters shown in Settings."""
    return {
        "image_weight": 1.0,
        "mask_weight": 0.25,
    }


def loss_per_sample(
    task: str,
    prediction: Any,
    target: Any,
    mask: Any,
    metadata_batch: Sequence[Dict[str, Any]],
    configuration: Dict[str, Any],
    parameters: Dict[str, Any],
) -> Any:
    """Return one scalar loss value per sample, shape ``[batch]``."""
    del task, metadata_batch, configuration
    import torch
    import torch.nn.functional as functional

    mask = mask.float().clamp(0.0, 1.0)
    target = target.float().clamp(0.0, 1.0)
    mask_logits = prediction[:, 0:1]
    restored = torch.sigmoid(prediction[:, 1:2])
    image_loss = torch.abs(restored - target).mean(dim=(1, 2, 3))
    mask_loss = functional.binary_cross_entropy_with_logits(
        mask_logits,
        mask,
        reduction="none",
    ).mean(dim=(1, 2, 3))
    return (
        float(parameters["image_weight"]) * image_loss
        + float(parameters["mask_weight"]) * mask_loss
    )
