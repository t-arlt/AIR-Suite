# -*- coding: utf-8 -*-
"""Composite motion-artifact correction loss."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "motion_composite",
    "display_name": "Motion · Composite L1 + Mask",
    "version": "1.0",
    "tasks": ["motion_artifact"],
    "description": (
        "Global and foreground L1 reconstruction with gradient, mask BCE "
        "and Dice supervision for motion-artifact correction."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    """Return editable parameters for this loss."""
    return {
        "mask_bce": 0.50,
        "mask_dice": 0.50,
        "image_global": 1.00,
        "image_foreground": 2.00,
        "image_gradient": 0.25,
        "json_severity_weight": 0.35,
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
    """Calculate the composite motion-correction loss per sample."""
    del task
    import torch

    from air_trainer.training.objectives import (
        gradient_difference,
        mask_losses,
        metadata_weights,
        restoration_outputs,
        runtime_loss_scales,
    )

    target = target.float().clamp(0.0, 1.0)
    mask = mask.float().clamp(0.0, 1.0)
    mask_logits, restored = restoration_outputs(prediction)
    bce, dice_loss, _score = mask_losses(mask_logits, mask)
    absolute = torch.abs(restored - target)
    global_l1 = absolute.mean(dim=(1, 2, 3))
    foreground_l1 = (absolute * mask).sum(dim=(1, 2, 3))
    foreground_l1 /= mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
    gradient = gradient_difference(restored, target)
    scales = runtime_loss_scales(configuration)
    combined = (
        scales["mask"] * float(parameters["mask_bce"]) * bce
        + scales["mask"]
        * float(parameters["mask_dice"])
        * dice_loss
        + scales["image"]
        * float(parameters["image_global"])
        * global_l1
        + scales["image"]
        * float(parameters["image_foreground"])
        * foreground_l1
        + scales["detail"]
        * float(parameters["image_gradient"])
        * gradient
    )
    weights = metadata_weights(
        "motion_artifact",
        metadata_batch,
        parameters,
        combined.device,
        combined.dtype,
    )
    return combined * weights
