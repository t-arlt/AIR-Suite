# -*- coding: utf-8 -*-
"""Standard L1 and SSIM restoration loss."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "generic_l1_ssim",
    "display_name": "Standard · L1 + SSIM",
    "version": "1.0",
    "tasks": ["denoising", "motion_artifact", "ring_artifact"],
    "description": (
        "A widely useful baseline combining pixelwise L1 fidelity with "
        "local structural similarity and optional mask supervision."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    return {
        "mask_bce": 0.10,
        "mask_dice": 0.10,
        "l1": 1.00,
        "ssim": 0.60,
        "json_severity_weight": 0.15,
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
        ssim_per_sample,
    )

    target = target.float().clamp(0.0, 1.0)
    mask = mask.float().clamp(0.0, 1.0)
    logits, restored = restoration_outputs(prediction)
    bce, dice_loss, _score = mask_losses(logits, mask)
    l1 = torch.abs(restored - target).mean(dim=(1, 2, 3))
    ssim_loss = 1.0 - ssim_per_sample(
        restored,
        target,
        configuration,
    )
    scales = runtime_loss_scales(configuration)
    combined = (
        scales["mask"] * float(parameters["mask_bce"]) * bce
        + scales["mask"] * float(parameters["mask_dice"]) * dice_loss
        + scales["image"] * float(parameters["l1"]) * l1
        + scales["detail"] * float(parameters["ssim"]) * ssim_loss
    )
    weights = metadata_weights(
        task,
        metadata_batch,
        parameters,
        combined.device,
        combined.dtype,
    )
    return combined * weights
