# -*- coding: utf-8 -*-
"""L1, SSIM and gradient loss for motion-artifact correction."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "motion_l1_ssim",
    "display_name": "Motion · L1 + SSIM",
    "version": "1.0",
    "tasks": ["motion_artifact"],
    "description": (
        "Global and foreground L1 error combined with SSIM, gradients and "
        "artifact-mask supervision."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    """Return editable parameters for this loss."""
    return {
        "mask_bce": 0.35,
        "mask_dice": 0.35,
        "global_l1": 1.00,
        "foreground_l1": 1.50,
        "ssim": 0.60,
        "gradient": 0.35,
        "json_severity_weight": 0.30,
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
    """Calculate L1, SSIM and gradient loss per sample."""
    del task
    import torch

    from air_trainer.training.objectives import (
        gradient_difference,
        mask_losses,
        metadata_weights,
        restoration_outputs,
        runtime_loss_scales,
        ssim_per_sample,
    )

    target = target.float().clamp(0.0, 1.0)
    mask = mask.float().clamp(0.0, 1.0)
    mask_logits, restored = restoration_outputs(prediction)
    bce, dice_loss, _score = mask_losses(mask_logits, mask)
    absolute = torch.abs(restored - target)
    global_l1 = absolute.mean(dim=(1, 2, 3))
    foreground_l1 = (absolute * mask).sum(dim=(1, 2, 3))
    foreground_l1 /= mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
    ssim_loss = 1.0 - ssim_per_sample(
        restored,
        target,
        configuration,
    )
    gradient = gradient_difference(restored, target)
    scales = runtime_loss_scales(configuration)
    combined = (
        scales["mask"] * float(parameters["mask_bce"]) * bce
        + scales["mask"]
        * float(parameters["mask_dice"])
        * dice_loss
        + scales["image"]
        * float(parameters["global_l1"])
        * global_l1
        + scales["image"]
        * float(parameters["foreground_l1"])
        * foreground_l1
        + scales["detail"] * float(parameters["ssim"]) * ssim_loss
        + scales["detail"]
        * float(parameters["gradient"])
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
