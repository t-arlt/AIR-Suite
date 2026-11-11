"""Inference configuration loading and atomic persistence."""

from __future__ import annotations

<<<<<<< HEAD
=======
from air_core.gui.appearance import apply_appearance

>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
import copy
import json
import os
from typing import Any, Dict

from air_inference.config.defaults import default_configuration
from air_inference.version import APP_VERSION


def deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge dictionaries without sharing mutable values."""
    result = copy.deepcopy(base)
    for key, value in update.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def save_json_atomic(path: str, data: Dict[str, Any]) -> None:
    """Write JSON through a temporary file and atomic replacement."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=4, ensure_ascii=False)
    os.replace(temporary, path)


def ensure_parameter_file(path: str) -> Dict[str, Any]:
    """Create the inference parameter file or add missing defaults."""
    defaults = default_configuration()
    if not os.path.isfile(path):
        save_json_atomic(path, defaults)
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise TypeError("The inference parameter file must be an object.")
    except Exception:
        loaded = {}
    merged = deep_merge(defaults, loaded)
<<<<<<< HEAD
=======
    apply_appearance(
        merged,
        legacy_colors=loaded.get("colors")
        if "appearance" not in loaded else None,
    )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    merged["application"]["version"] = APP_VERSION
    if merged != loaded:
        save_json_atomic(path, merged)
    return merged


def load_configuration(path: str) -> Dict[str, Any]:
    """Load a normalized inference configuration."""
    return ensure_parameter_file(path)
