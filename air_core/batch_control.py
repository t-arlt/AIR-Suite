"""Conservative dynamic-batch control shared by AIR applications."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, Optional, Tuple

import numpy as np


def batch_signature(
    *,
    task: str,
    network_name: str,
    network_hash: str,
    loss_name: str,
    loss_hash: str,
    gpu_signature: str,
    patch_size: int,
    base_channels: int,
    use_amp: bool,
) -> str:
    """Return a stable hardware/architecture signature for batch control."""
    payload = {
        "task": task,
        "network": network_name,
        "network_hash": network_hash,
        "loss": loss_name,
        "loss_hash": loss_hash,
        "gpu_signature": gpu_signature,
        "patch_size": int(patch_size),
        "base_channels": int(base_channels),
        "use_amp": bool(use_amp),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def initialize_batch_state(
    previous: Optional[Dict[str, Any]],
    signature: str,
    selected_batch: int,
    safe_maximum: int,
    settings: Dict[str, Any],
) -> Tuple[int, Dict[str, Any], bool]:
    """Initialize or reuse one candidate's conservative batch state.

    A signature change indicates different GPUs, network source, loss source,
    patch size, network width or AMP mode. In that case the isolated probe is
    treated as a new hardware/architecture calibration.
    """
    state = copy.deepcopy(previous) if isinstance(previous, dict) else {}
    minimum = max(1, int(settings.get("minimum_per_gpu", 1)))
    maximum = max(minimum, int(settings.get("maximum_per_gpu", 128)))
    safe = int(np.clip(max(1, safe_maximum), minimum, maximum))
    selected = int(np.clip(max(1, selected_batch), minimum, safe))
    changed = str(state.get("signature", "")) != str(signature)
    if changed:
        state = {
            "signature": str(signature),
            "batch_per_gpu": selected,
            "safe_maximum": safe,
            "measurements": [],
            "trend": "stable",
            "adjustments": 0,
            "last_reason": "hardware_or_architecture_calibration",
        }
        return selected, state, True
    state["signature"] = str(signature)
    state["safe_maximum"] = safe
    current = int(state.get("batch_per_gpu", selected))
    current = int(np.clip(current, minimum, safe))
    state["batch_per_gpu"] = current
    state.setdefault("measurements", [])
    state.setdefault("trend", "stable")
    state.setdefault("adjustments", 0)
    state.setdefault("last_reason", "reused_stable_batch")
    return current, state, False


def _bounded_batch(
    value: int,
    state: Dict[str, Any],
    settings: Dict[str, Any],
) -> int:
    minimum = max(1, int(settings.get("minimum_per_gpu", 1)))
    configured_maximum = max(
        minimum,
        int(settings.get("maximum_per_gpu", 128)),
    )
    safe_maximum = max(
        minimum,
        int(state.get("safe_maximum", configured_maximum)),
    )
    maximum = min(configured_maximum, safe_maximum)
    return int(np.clip(max(1, int(value)), minimum, maximum))


def observe_vram_and_adjust(
    state: Dict[str, Any],
    current_batch: int,
    peak_vram_percent: float,
    settings: Dict[str, Any],
) -> Tuple[int, Dict[str, Any], str]:
    """Update a batch after confirmed VRAM measurements.

    Several consecutive out-of-range measurements are required before a ramp
    starts. Once confirmed, the batch changes by the configured percentage per
    epoch until the VRAM target band is reached. This deliberately keeps batch
    size out of the scientific hyperparameter search.
    """
    updated = copy.deepcopy(state)
    current = _bounded_batch(current_batch, updated, settings)
    if not bool(settings.get("enabled", True)):
        updated["batch_per_gpu"] = current
        return current, updated, "dynamic_batch_disabled"
    try:
        peak = float(peak_vram_percent)
    except (TypeError, ValueError):
        peak = float("nan")
    if not np.isfinite(peak):
        updated["batch_per_gpu"] = current
        return current, updated, "missing_vram_measurement"

    low = float(settings.get("target_vram_low_percent", 62.0))
    high = float(settings.get("target_vram_high_percent", 90.0))
    required = max(2, int(settings.get("required_measurements", 3)))
    window_size = max(required, int(settings.get("measurement_window", 4)))
    measurements = list(updated.get("measurements", []))
    measurements.append(peak)
    measurements = measurements[-window_size:]
    updated["measurements"] = measurements
    updated["last_peak_vram_percent"] = peak
    trend = str(updated.get("trend", "stable"))

    if low <= peak <= high:
        updated["trend"] = "stable"
        updated["batch_per_gpu"] = current
        updated["last_reason"] = "vram_within_target_band"
        return current, updated, "vram_within_target_band"

    confirmed_low = len(measurements) >= required and all(
        value < low for value in measurements[-required:]
    )
    confirmed_high = len(measurements) >= required and all(
        value > high for value in measurements[-required:]
    )
    if trend == "stable":
        if confirmed_low:
            trend = "increase"
        elif confirmed_high:
            trend = "decrease"
        else:
            updated["batch_per_gpu"] = current
            updated["last_reason"] = "awaiting_confirmed_vram_trend"
            return current, updated, "awaiting_confirmed_vram_trend"

    increase_percent = max(
        0.0,
        float(settings.get("increase_percent_per_epoch", 10.0)),
    )
    decrease_percent = max(
        0.0,
        float(settings.get("decrease_percent_per_epoch", 10.0)),
    )
    next_batch = current
    reason = "stable"
    if trend == "increase":
        if peak < low:
            factor = 1.0 + increase_percent / 100.0
            proposal = max(current + 1, int(round(current * factor)))
            next_batch = _bounded_batch(proposal, updated, settings)
            reason = "confirmed_low_vram_ramp_up"
        else:
            trend = "stable"
            reason = "increase_ramp_completed"
    elif trend == "decrease":
        if peak > high:
            factor = max(0.0, 1.0 - decrease_percent / 100.0)
            proposal = min(current - 1, int(round(current * factor)))
            next_batch = _bounded_batch(proposal, updated, settings)
            reason = "confirmed_high_vram_ramp_down"
        else:
            trend = "stable"
            reason = "decrease_ramp_completed"

    if next_batch == current and reason.startswith("confirmed_"):
        trend = "stable"
        reason = "batch_limit_reached"
    if next_batch != current:
        updated["adjustments"] = int(updated.get("adjustments", 0)) + 1
        updated["measurements"] = [peak]
    updated["trend"] = trend
    updated["batch_per_gpu"] = next_batch
    updated["last_reason"] = reason
    return next_batch, updated, reason
