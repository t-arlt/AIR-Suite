# -*- coding: utf-8 -*-
"""Detail-preserving composite loss for denoising."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "denoising_detail_preserving",
    "display_name": "Denoising · Detail-Preserving Composite",
    "version": "1.0",
    "tasks": ["denoising"],
    "description": (
        "Charbonnier reconstruction, detail weighting, gradient and SSIM "
        "terms, plus noise-mask BCE and Dice losses."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    """Return editable parameters for this loss."""
    return {
        "noise_bce": 0.35,
        "noise_dice": 0.25,
        "image_charbonnier": 1.00,
        "image_detail": 1.50,
        "image_gradient": 0.50,
        "image_ssim": 0.75,
        "residual_mean": 0.10,
        "charbonnier_epsilon": 0.001,
        "detail_weight_gain": 4.0,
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
    """Calculate the detail-preserving denoising loss per sample."""
    del task
    import torch
    import torch.nn.functional as functional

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
    bce, dice_loss, _dice_score = mask_losses(mask_logits, mask)
    difference = restored - target
    epsilon = max(float(parameters["charbonnier_epsilon"]), 1e-8)
    charbonnier_map = torch.sqrt(difference.square() + epsilon**2)
    charbonnier = charbonnier_map.mean(dim=(1, 2, 3))
    local_mean = functional.avg_pool2d(
        target,
        kernel_size=3,
        stride=1,
        padding=1,
    )
    detail_strength = torch.abs(target - local_mean)
    detail_reference = detail_strength.mean(
        dim=(1, 2, 3),
        keepdim=True,
    ).clamp_min(1e-5)
    detail_weight = 1.0 + float(parameters["detail_weight_gain"]) * (
        detail_strength / detail_reference
    ).clamp(0.0, 5.0)
    detail_loss = (charbonnier_map * detail_weight).mean(
        dim=(1, 2, 3)
    )
    gradient = gradient_difference(restored, target)
    ssim_loss = 1.0 - ssim_per_sample(
        restored,
        target,
        configuration,
    )
    residual_mean = torch.abs(difference.mean(dim=(1, 2, 3)))
    scales = runtime_loss_scales(configuration)
    combined = (
        scales["mask"] * float(parameters["noise_bce"]) * bce
        + scales["mask"]
        * float(parameters["noise_dice"])
        * dice_loss
        + scales["image"]
        * float(parameters["image_charbonnier"])
        * charbonnier
        + scales["detail"]
        * float(parameters["image_detail"])
        * detail_loss
        + scales["detail"]
        * float(parameters["image_gradient"])
        * gradient
        + scales["detail"]
        * float(parameters["image_ssim"])
        * ssim_loss
        + scales["detail"]
        * float(parameters["residual_mean"])
        * residual_mean
    )
    weights = metadata_weights(
        "denoising",
        metadata_batch,
        parameters,
        combined.device,
        combined.dtype,
    )
    return combined * weights
