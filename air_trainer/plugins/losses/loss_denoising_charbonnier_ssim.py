# -*- coding: utf-8 -*-
"""Compact Charbonnier, SSIM and gradient loss for denoising."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "denoising_charbonnier_ssim",
    "display_name": "Denoising · Charbonnier + SSIM",
    "version": "1.0",
    "tasks": ["denoising"],
    "description": (
        "A compact denoising objective balancing robust Charbonnier error, "
        "SSIM, gradients and optional noise-mask supervision."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    """Return editable parameters for this loss."""
    return {
        "mask_bce": 0.20,
        "mask_dice": 0.15,
        "charbonnier": 1.00,
        "ssim": 0.80,
        "gradient": 0.40,
        "charbonnier_epsilon": 0.001,
        "json_severity_weight": 0.25,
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
    """Calculate a compact robust denoising objective per sample."""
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
    difference = restored - target
    epsilon = max(float(parameters["charbonnier_epsilon"]), 1e-8)
    charbonnier = torch.sqrt(
        difference.square() + epsilon**2
    ).mean(dim=(1, 2, 3))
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
        * float(parameters["charbonnier"])
        * charbonnier
        + scales["detail"] * float(parameters["ssim"]) * ssim_loss
        + scales["detail"] * float(parameters["gradient"]) * gradient
    )
    weights = metadata_weights(
        "denoising",
        metadata_batch,
        parameters,
        combined.device,
        combined.dtype,
    )
    return combined * weights
