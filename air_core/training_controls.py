"""Portable, atomic training controls shared by GUI and worker processes.

Values are applied at safe epoch/round boundaries; the GUI never owns CUDA.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Mapping


def control_path(output_paths: Mapping[str, str]) -> str:
    """Use the same location in trainer controller and child processes."""
    return os.path.join(output_paths["logs"], "training_controls.json")


def validate_controls(values: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a compact, version-independent runtime command."""
    autonomous = bool(values.get("autonomous", True))
    result: Dict[str, Any] = {"autonomous": autonomous}
    if "auto_batch_enabled" in values:
        result["auto_batch_enabled"] = bool(values["auto_batch_enabled"])
    limits = {
        "learning_rate": (1e-8, 1.0, float),
        "weight_decay": (0.0, 1.0, float),
        "batch_per_gpu": (1, 1024, int),
    }
    for key, (lower, upper, convert) in limits.items():
        if key not in values:
            continue
        value = convert(values[key])
        if not math.isfinite(float(value)) or not lower <= value <= upper:
            raise ValueError(f"Invalid {key}: {value}")
        result[key] = value
    return result


def write_controls(path: str, values: Mapping[str, Any]) -> None:
    """Publish one complete snapshot without exposing partial JSON reads."""
    from uuid import uuid4

    payload = validate_controls(values)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + "." + uuid4().hex)
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(str(temporary), str(destination))
    finally:
        if temporary.exists():
            temporary.unlink()


def read_controls(path: str, fallback: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a valid snapshot or known-good fallback on transient I/O errors."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            values = json.load(handle)
        if not isinstance(values, dict):
            raise ValueError("Control file must contain a JSON object")
        return validate_controls(values)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return validate_controls(fallback)


def apply_control_configuration(
    configuration: Dict[str, Any], controls: Mapping[str, Any]
) -> None:
    """Apply task-scientific controls, retaining baseline hardware policy."""
    settings = validate_controls(controls)
    autonomous = settings["autonomous"]
    # Remember configured user policy once; switching back to autonomous
    # must not accidentally inherit disabled manual-only adaptations.
    baseline = configuration.setdefault("_runtime_control_baseline", {
        "dynamic_batch": bool(
            configuration["adaptive"]["dynamic_batch"].get("enabled", True)
        ),
        "auto_batch": bool(
            configuration["hardware"]["auto_batch"].get("enabled", True)
        ),
        "tournament": str(
            configuration["adaptive"]["network_tournament"].get(
                "mode", "all"
            )
        ),
    })
    configuration["adaptive"]["enabled"] = autonomous
    auto_enabled = bool(settings.get(
        "auto_batch_enabled", baseline["auto_batch"]
    ))
    configuration["hardware"]["auto_batch"]["enabled"] = auto_enabled
    configuration["adaptive"]["dynamic_batch"]["enabled"] = (
        bool(baseline["dynamic_batch"])
        and autonomous and auto_enabled
    )
    configuration["adaptive"]["network_tournament"]["mode"] = (
        str(baseline["tournament"]) if autonomous else "all"
    )
    if not autonomous:
        for key in ("learning_rate", "weight_decay"):
            if key in settings:
                configuration["training"][key] = settings[key]
        if "batch_per_gpu" in settings:
            configuration["hardware"]["batch_per_gpu"] = settings[
                "batch_per_gpu"
            ]
