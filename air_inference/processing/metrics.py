"""Ground-truth-free restoration indicators and optional reference metrics."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def _gradient_energy(array: np.ndarray) -> float:
    work = np.asarray(array, dtype=np.float32)
    gradient_x = np.diff(work, axis=-1)
    gradient_y = np.diff(work, axis=-2)
    return float(
        0.5 * np.mean(np.abs(gradient_x))
        + 0.5 * np.mean(np.abs(gradient_y))
    )


def confidence_from_prediction(
    input_normalized: np.ndarray,
    restored_normalized: np.ndarray,
    mask_probability: np.ndarray,
    error_percentile: float,
) -> Dict[str, np.ndarray]:
<<<<<<< HEAD
    """Estimate confidence from mask entropy and correction magnitude."""
    mask = np.clip(mask_probability, 0.0, 1.0).astype(np.float32)
    entropy_proxy = 4.0 * mask * (1.0 - mask)
    residual = np.abs(restored_normalized - input_normalized).astype(
        np.float32
    )
    finite = residual[np.isfinite(residual)]
    percentile = float(np.clip(error_percentile, 50.0, 100.0))
    scale = float(np.percentile(finite, percentile)) if finite.size else 1.0
    if not np.isfinite(scale) or scale <= 1e-8:
        scale = 1.0
    residual_proxy = np.clip(residual / scale, 0.0, 1.0)
    uncertainty = np.clip(
        0.65 * entropy_proxy + 0.35 * residual_proxy,
        0.0,
        1.0,
    ).astype(np.float32)
    confidence = (1.0 - uncertainty).astype(np.float32)
    return {
        "confidence": confidence,
        "uncertainty": uncertainty,
        "residual": residual,
    }
=======
    """Calculate bounded-confidence maps using reusable float32 buffers.

    Confidence is a heuristic restoration indicator, not calibrated
    uncertainty or proof of correctness.
    """
    # One temporary array holds the residual and is reused after scaling.
    residual = np.subtract(
        restored_normalized, input_normalized, dtype=np.float32
    )
    np.abs(residual, out=residual)
    valid = residual[np.isfinite(residual)]
    percentile = float(np.clip(error_percentile, 50.0, 100.0))
    scale = float(np.percentile(valid, percentile)) if valid.size else 1.0
    del valid
    if not np.isfinite(scale) or scale <= 1e-8:
        scale = 1.0
    np.divide(residual, scale, out=residual)
    np.clip(residual, 0.0, 1.0, out=residual)

    # Reuse a single mask buffer as the final uncertainty array.
    uncertainty = np.array(mask_probability, dtype=np.float32, copy=True)
    np.clip(uncertainty, 0.0, 1.0, out=uncertainty)
    complement = np.subtract(1.0, uncertainty)
    np.multiply(uncertainty, complement, out=uncertainty)
    del complement
    uncertainty *= 2.6  # 0.65 * 4, binary-mask entropy proxy.
    residual *= 0.35
    uncertainty += residual
    del residual
    np.clip(uncertainty, 0.0, 1.0, out=uncertainty)
    confidence = np.subtract(1.0, uncertainty)
    return {"confidence": confidence, "uncertainty": uncertainty}
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)


def _ssim_global(reference: np.ndarray, prediction: np.ndarray) -> float:
    x = np.asarray(reference, dtype=np.float64)
    y = np.asarray(prediction, dtype=np.float64)
    mean_x = float(np.mean(x))
    mean_y = float(np.mean(y))
    variance_x = float(np.var(x))
    variance_y = float(np.var(y))
    covariance = float(np.mean((x - mean_x) * (y - mean_y)))
    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * mean_x * mean_y + c1) * (2.0 * covariance + c2)
    denominator = (
        (mean_x**2 + mean_y**2 + c1)
        * (variance_x + variance_y + c2)
    )
    return float(numerator / max(denominator, 1e-12))


def optional_reference_metrics(
    restored: np.ndarray,
    reference: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Return PSNR, SSIM and MAE only when a matching GT is available."""
    if reference is None or restored.shape != reference.shape:
        return {"reference_mae": "", "reference_psnr": "", "reference_ssim": ""}
    target = np.asarray(reference, dtype=np.float32)
    prediction = np.asarray(restored, dtype=np.float32)
    difference = prediction - target
    mae = float(np.mean(np.abs(difference)))
    mse = float(np.mean(difference**2))
    data_range = float(np.max(target) - np.min(target))
    if data_range <= 0.0:
        data_range = 1.0
    psnr = float(10.0 * np.log10(data_range**2 / max(mse, 1e-12)))
    return {
        "reference_mae": mae,
        "reference_psnr": psnr,
        "reference_ssim": _ssim_global(target, prediction),
    }


def image_statistics(
    input_array: np.ndarray,
    output_array: np.ndarray,
    normalized_input: np.ndarray,
    normalized_output: np.ndarray,
    confidence: np.ndarray,
    uncertainty: np.ndarray,
    reference: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Return traceable per-image statistics and no-reference indicators."""
    input_float = np.asarray(input_array, dtype=np.float64)
    output_float = np.asarray(output_array, dtype=np.float64)
    correction = normalized_output - normalized_input
    input_gradient = _gradient_energy(normalized_input)
    output_gradient = _gradient_energy(normalized_output)
    std_input = float(np.std(input_float))
    std_output = float(np.std(output_float))
    result: Dict[str, Any] = {
        "input_min": float(np.min(input_float)),
        "input_max": float(np.max(input_float)),
        "input_mean": float(np.mean(input_float)),
        "input_std": std_input,
        "output_min": float(np.min(output_float)),
        "output_max": float(np.max(output_float)),
        "output_mean": float(np.mean(output_float)),
        "output_std": std_output,
        "correction_mae_normalized": float(np.mean(np.abs(correction))),
        "correction_rmse_normalized": float(
            np.sqrt(np.mean(correction**2))
        ),
        "mean_shift_normalized": float(np.mean(correction)),
        "std_ratio": std_output / max(std_input, 1e-12),
        "edge_retention_ratio": output_gradient / max(input_gradient, 1e-12),
        "confidence_mean": float(np.mean(confidence)),
        "confidence_p05": float(np.percentile(confidence, 5.0)),
        "uncertainty_mean": float(np.mean(uncertainty)),
        "uncertainty_p95": float(np.percentile(uncertainty, 95.0)),
    }
    result.update(optional_reference_metrics(output_array, reference))
    return result
