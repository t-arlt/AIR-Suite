# -*- coding: utf-8 -*-
"""Standard robust Charbonnier restoration loss."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "generic_charbonnier",
    "display_name": "Standard · Charbonnier",
    "version": "1.0",
    "tasks": ["denoising", "motion_artifact", "ring_artifact"],
    "description": (
        "A differentiable robust-L1 baseline that is less sensitive to "
        "outliers than MSE and remains simple to interpret."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    return {
        "mask_bce": 0.10,
        "mask_dice": 0.10,
        "charbonnier": 1.00,
        "epsilon": 0.001,
        "json_severity_weight": 0.10,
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
    import torch

    from air_trainer.training.objectives import (
        mask_losses,
        metadata_weights,
        restoration_outputs,
        runtime_loss_scales,
    )

    target = target.float().clamp(0.0, 1.0)
    mask = mask.float().clamp(0.0, 1.0)
    logits, restored = restoration_outputs(prediction)
    bce, dice_loss, _score = mask_losses(logits, mask)
    epsilon = max(float(parameters["epsilon"]), 1e-8)
    robust = torch.sqrt(
        (restored - target).square() + epsilon**2
    ).mean(dim=(1, 2, 3))
    scales = runtime_loss_scales(configuration)
    combined = (
        scales["mask"] * float(parameters["mask_bce"]) * bce
        + scales["mask"] * float(parameters["mask_dice"]) * dice_loss
        + scales["image"]
        * float(parameters["charbonnier"])
        * robust
    )
    weights = metadata_weights(
        task,
        metadata_batch,
        parameters,
        combined.device,
        combined.dtype,
    )
    return combined * weights
