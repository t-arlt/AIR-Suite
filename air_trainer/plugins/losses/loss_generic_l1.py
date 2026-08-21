# -*- coding: utf-8 -*-
"""Standard mean absolute error restoration loss."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "generic_l1",
    "display_name": "Standard · L1 / MAE",
    "version": "1.0",
    "tasks": ["denoising", "motion_artifact", "ring_artifact"],
    "description": (
        "A transparent baseline using mean absolute reconstruction error "
        "with optional mask BCE and Dice supervision."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    return {
        "mask_bce": 0.10,
        "mask_dice": 0.10,
        "l1": 1.00,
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
    l1 = torch.abs(restored - target).mean(dim=(1, 2, 3))
    scales = runtime_loss_scales(configuration)
    combined = (
        scales["mask"] * float(parameters["mask_bce"]) * bce
        + scales["mask"] * float(parameters["mask_dice"]) * dice_loss
        + scales["image"] * float(parameters["l1"]) * l1
    )
    weights = metadata_weights(
        task,
        metadata_batch,
        parameters,
        combined.device,
        combined.dtype,
    )
    return combined * weights
