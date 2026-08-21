# -*- coding: utf-8 -*-
"""Generic Huber and gradient restoration loss."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "generic_huber_gradient",
    "display_name": "Generic · Huber + Gradient",
    "version": "1.0",
    "tasks": ["denoising", "motion_artifact", "ring_artifact"],
    "description": (
        "A conservative generic objective using Smooth L1/Huber error, "
        "gradients and optional mask supervision."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    """Return editable parameters for this loss."""
    return {
        "mask_bce": 0.20,
        "mask_dice": 0.20,
        "huber": 1.00,
        "gradient": 0.35,
        "huber_beta": 0.02,
        "json_severity_weight": 0.20,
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
    """Calculate a generic Huber-plus-gradient objective per sample."""
    import torch.nn.functional as functional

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
    huber = functional.smooth_l1_loss(
        restored,
        target,
        reduction="none",
        beta=max(float(parameters["huber_beta"]), 1e-6),
    ).mean(dim=(1, 2, 3))
    gradient = gradient_difference(restored, target)
    scales = runtime_loss_scales(configuration)
    combined = (
        scales["mask"] * float(parameters["mask_bce"]) * bce
        + scales["mask"]
        * float(parameters["mask_dice"])
        * dice_loss
        + scales["image"] * float(parameters["huber"]) * huber
        + scales["detail"]
        * float(parameters["gradient"])
        * gradient
    )
    weights = metadata_weights(
        task,
        metadata_batch,
        parameters,
        combined.device,
        combined.dtype,
    )
    return combined * weights
