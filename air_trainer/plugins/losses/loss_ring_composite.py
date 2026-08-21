# -*- coding: utf-8 -*-
"""Composite loss specialized for CT ring-artifact correction."""

from __future__ import annotations

from typing import Any, Dict, Sequence

PLUGIN_INFO: Dict[str, Any] = {
    "name": "ring_composite",
    "display_name": "Ring · L1 + SSIM + Radial Gradient",
    "version": "1.0",
    "tasks": ["ring_artifact"],
    "description": (
        "Combines global and GT-foreground L1, SSIM, Cartesian gradients, "
        "a center-aware radial-gradient term and GT-mask supervision."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    """Return editable parameters for the ring-artifact objective."""
    return {
        "mask_bce": 0.25,
        "mask_dice": 0.25,
        "global_l1": 1.00,
        "foreground_l1": 1.25,
        "ssim": 0.70,
        "gradient": 0.35,
        "radial_gradient": 0.65,
        "json_severity_weight": 0.30,
    }


def _radial_gradient_difference(restored: Any, target: Any) -> Any:
    """Compare image gradients projected onto center-directed unit vectors."""
    import torch

    height = restored.shape[-2]
    width = restored.shape[-1]
    dtype = restored.dtype
    device = restored.device
    y_coord = torch.linspace(
        -1.0,
        1.0,
        height,
        device=device,
        dtype=dtype,
    ).view(1, 1, height, 1)
    x_coord = torch.linspace(
        -1.0,
        1.0,
        width,
        device=device,
        dtype=dtype,
    ).view(1, 1, 1, width)
    radius = torch.sqrt(x_coord.square() + y_coord.square()).clamp_min(1e-6)
    unit_x = x_coord / radius
    unit_y = y_coord / radius
    restored_x = restored[..., :, 1:] - restored[..., :, :-1]
    restored_y = restored[..., 1:, :] - restored[..., :-1, :]
    target_x = target[..., :, 1:] - target[..., :, :-1]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    radial_restored = (
        restored_x[..., :-1, :] * unit_x[..., :-1, 1:]
        + restored_y[..., :, :-1] * unit_y[..., 1:, :-1]
    )
    radial_target = (
        target_x[..., :-1, :] * unit_x[..., :-1, 1:]
        + target_y[..., :, :-1] * unit_y[..., 1:, :-1]
    )
    return torch.abs(radial_restored - radial_target).mean(
        dim=(1, 2, 3)
    )


def loss_per_sample(
    task: str,
    prediction: Any,
    target: Any,
    mask: Any,
    metadata_batch: Sequence[Dict[str, Any]],
    configuration: Dict[str, Any],
    parameters: Dict[str, Any],
) -> Any:
    """Calculate the ring-correction objective per sample."""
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
    radial = _radial_gradient_difference(restored, target)
    scales = runtime_loss_scales(configuration)
    combined = (
        scales["mask"] * float(parameters["mask_bce"]) * bce
        + scales["mask"] * float(parameters["mask_dice"]) * dice_loss
        + scales["image"] * float(parameters["global_l1"]) * global_l1
        + scales["image"]
        * float(parameters["foreground_l1"])
        * foreground_l1
        + scales["detail"] * float(parameters["ssim"]) * ssim_loss
        + scales["detail"] * float(parameters["gradient"]) * gradient
        + scales["detail"]
        * float(parameters["radial_gradient"])
        * radial
    )
    weights = metadata_weights(
        "ring_artifact",
        metadata_batch,
        parameters,
        combined.device,
        combined.dtype,
    )
    return combined * weights
