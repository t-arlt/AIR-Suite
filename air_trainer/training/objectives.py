"""Shared differentiable helpers and quality metrics for loss plug-ins."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

from air_trainer.constants import TASK_DENOISING, TASK_RING


def spatial_gradient(
    tensor: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calculate forward differences along both image axes."""
    gradient_x = tensor[..., :, 1:] - tensor[..., :, :-1]
    gradient_y = tensor[..., 1:, :] - tensor[..., :-1, :]
    return gradient_x, gradient_y


def restoration_outputs(
    prediction: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return mask logits and the restored image in the range [0, 1]."""
    if prediction.ndim != 4 or prediction.shape[1] < 2:
        raise ValueError(
            "A restoration CNN must return [B, >=2, H, W]."
        )
    return prediction[:, 0:1], torch.sigmoid(prediction[:, 1:2])


def mask_losses(
    logits: torch.Tensor,
    target_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return BCE loss, Dice loss and Dice score per sample."""
    bce = F.binary_cross_entropy_with_logits(
        logits,
        target_mask,
        reduction="none",
    ).mean(dim=(1, 2, 3))
    probability = torch.sigmoid(logits)
    intersection = (probability * target_mask).sum(dim=(1, 2, 3))
    denominator = (
        probability.sum(dim=(1, 2, 3))
        + target_mask.sum(dim=(1, 2, 3))
    )
    dice_score = (2.0 * intersection + 1.0) / (denominator + 1.0)
    return bce, 1.0 - dice_score, dice_score


def ssim_per_sample(
    prediction: torch.Tensor,
    target: torch.Tensor,
    configuration: Dict[str, Any],
) -> torch.Tensor:
    """Calculate a differentiable local SSIM approximation."""
    metrics = configuration["metrics"]
    window = max(3, int(metrics["ssim_window"]))
    if window % 2 == 0:
        window += 1
    padding = window // 2
    data_range = float(metrics["data_range"])
    constant_1 = (0.01 * data_range) ** 2
    constant_2 = (0.03 * data_range) ** 2
    mean_prediction = F.avg_pool2d(
        prediction,
        window,
        stride=1,
        padding=padding,
    )
    mean_target = F.avg_pool2d(
        target,
        window,
        stride=1,
        padding=padding,
    )
    variance_prediction = F.avg_pool2d(
        prediction * prediction,
        window,
        stride=1,
        padding=padding,
    ) - mean_prediction.square()
    variance_target = F.avg_pool2d(
        target * target,
        window,
        stride=1,
        padding=padding,
    ) - mean_target.square()
    covariance = F.avg_pool2d(
        prediction * target,
        window,
        stride=1,
        padding=padding,
    ) - mean_prediction * mean_target
    numerator = (
        (2.0 * mean_prediction * mean_target + constant_1)
        * (2.0 * covariance + constant_2)
    )
    denominator = (
        (mean_prediction.square() + mean_target.square() + constant_1)
        * (variance_prediction + variance_target + constant_2)
    )
    return (
        numerator / denominator.clamp_min(1e-8)
    ).mean(dim=(1, 2, 3)).clamp(-1.0, 1.0)


def gradient_difference(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Return an L1 gradient mismatch per sample."""
    prediction_x, prediction_y = spatial_gradient(prediction)
    target_x, target_y = spatial_gradient(target)
    difference = torch.abs(prediction_x - target_x).mean(
        dim=(1, 2, 3)
    )
    difference += torch.abs(prediction_y - target_y).mean(
        dim=(1, 2, 3)
    )
    return difference


def edge_magnitude_difference(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Return an L1 mismatch between gradient magnitudes per sample."""
    prediction_x, prediction_y = spatial_gradient(prediction)
    target_x, target_y = spatial_gradient(target)
    prediction_magnitude = torch.sqrt(
        prediction_x[..., :-1, :].square()
        + prediction_y[..., :, :-1].square()
        + 1e-8
    )
    target_magnitude = torch.sqrt(
        target_x[..., :-1, :].square()
        + target_y[..., :, :-1].square()
        + 1e-8
    )
    return torch.abs(prediction_magnitude - target_magnitude).mean(
        dim=(1, 2, 3)
    )


def runtime_loss_scales(configuration: Dict[str, Any]) -> Dict[str, float]:
    """Return adaptive mask, image and detail scales."""
    runtime = configuration.get("loss", {}).get("runtime_scales", {})
    return {
        "mask": float(runtime.get("mask", 1.0)),
        "image": float(runtime.get("image", 1.0)),
        "detail": float(runtime.get("detail", 1.0)),
    }


def metadata_weights(
    task: str,
    metadata_batch: Sequence[Dict[str, Any]],
    parameters: Dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Weight synthetically difficult samples slightly more strongly."""
    values = []
    gain = float(
        parameters.get(
            "json_severity_weight",
            parameters.get("metadata_severity_weight", 0.0),
        )
    )
    for metadata in metadata_batch:
        try:
            if task == TASK_DENOISING:
                white = float(metadata.get("white_std", 0.0)) / 0.12
                pink = float(metadata.get("pink_std", 0.0)) / 0.10
                hot = float(metadata.get("hot_density", 0.0)) / 0.0005
                severity = 0.40 * white + 0.40 * pink + 0.20 * hot
            elif task == TASK_RING:
                count = float(metadata.get("ring_count", 0.0)) / 20.0
                intensity = float(
                    metadata.get("ring_intensity_fraction", 0.0)
                ) / 0.60
                width = float(metadata.get("ring_width_pixels", 0.0)) / 10.0
                shift = float(
                    metadata.get("ring_center_shift_pixels", 0.0)
                ) / 20.0
                severity = (
                    0.30 * count
                    + 0.35 * intensity
                    + 0.20 * width
                    + 0.15 * shift
                )
            else:
                move = float(metadata.get("move_amp", 0.0)) / 0.03
                scale = float(metadata.get("scale_amp", 0.0)) / 0.15
                vibration = float(
                    metadata.get("vibration_amplitude_pixels", 0.0)
                ) / 3.0
                severity = 0.40 * move + 0.40 * scale
                severity += 0.20 * vibration
            values.append(1.0 + gain * max(0.0, severity))
        except Exception:
            values.append(1.0)
    return torch.tensor(values, device=device, dtype=dtype)


def quality_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    configuration: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    """Calculate restoration and mask metrics per sample."""
    _mask_logits, restored = restoration_outputs(prediction)
    mask_probability = torch.sigmoid(prediction[:, 0:1]).float()
    target = target.float().clamp(0.0, 1.0)
    mask = mask.float().clamp(0.0, 1.0)
    difference = restored.float() - target
    mae = difference.abs().mean(dim=(1, 2, 3))
    mse = difference.square().mean(dim=(1, 2, 3)).clamp_min(1e-10)
    data_range = float(configuration["metrics"]["data_range"])
    psnr = 10.0 * torch.log10(
        torch.tensor(
            data_range**2,
            device=mse.device,
            dtype=mse.dtype,
        )
        / mse
    )
    ssim = ssim_per_sample(restored.float(), target, configuration)
    gradient_error = gradient_difference(restored.float(), target)
    edge_error = edge_magnitude_difference(restored.float(), target)
    intersection = (mask_probability * mask).sum(dim=(1, 2, 3))
    dice_score = (2.0 * intersection + 1.0) / (
        mask_probability.sum(dim=(1, 2, 3))
        + mask.sum(dim=(1, 2, 3))
        + 1.0
    )
    return {
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim,
        "edge_error": edge_error,
        "gradient_error": gradient_error,
        "mask_dice": dice_score,
    }
