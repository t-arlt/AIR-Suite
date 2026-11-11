"""Configuration loading, migration, merging and atomic persistence."""

from __future__ import annotations

<<<<<<< HEAD
=======
from air_core.gui.appearance import apply_appearance

>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
import copy
import json
import os
from datetime import datetime
from typing import Any, Dict, Iterable, Tuple

from air_trainer.config.defaults import default_configuration
from air_trainer.version import APP_VERSION


def deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge mappings without sharing mutable values."""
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


def _migrate_legacy_loss_sections(loaded: Dict[str, Any]) -> None:
    """Move version-04 embedded losses into version-05 loss plugins."""
    loss_root = loaded.setdefault("loss", {})
    parameters = loss_root.setdefault("parameters", {})
    denoising = loaded.pop("denoising_loss", None)
    if isinstance(denoising, dict):
        parameters.setdefault("denoising_detail_preserving", denoising)
    motion = loaded.pop("motion_loss", None)
    if isinstance(motion, dict):
        parameters.setdefault("motion_composite", motion)
    defaults = loss_root.setdefault("default_by_task", {})
    if defaults.get("denoising") in {None, "balanced_restoration"}:
        defaults["denoising"] = "denoising_detail_preserving"
    if defaults.get("motion_artifact") in {None, "balanced_restoration"}:
        defaults["motion_artifact"] = "motion_composite"
    if defaults.get("ring_artifact") in {None, "balanced_restoration"}:
        defaults["ring_artifact"] = "ring_composite"


def ensure_parameter_file(path: str) -> Dict[str, Any]:
    """Create a parameter file and add missing defaults when required."""
    defaults = default_configuration()
    if not os.path.isfile(path):
        save_json_atomic(path, defaults)
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise TypeError("The parameter file must contain a JSON object.")
    except Exception:
        backup = f"{path}.invalid_{datetime.now():%Y%m%d_%H%M%S}"
        try:
            os.replace(path, backup)
        except OSError:
            pass
        save_json_atomic(path, defaults)
        return defaults
    _migrate_legacy_loss_sections(loaded)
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
    """Load and normalize a selected parameter file."""
    return ensure_parameter_file(path)


def get_nested(mapping: Dict[str, Any], path: Iterable[str]) -> Any:
    """Return one nested value."""
    current: Any = mapping
    for key in path:
        current = current[key]
    return current


def set_nested(mapping: Dict[str, Any], path: Iterable[str], value: Any) -> None:
    """Assign one nested value."""
    keys = list(path)
    if not keys:
        raise ValueError("The configuration path is empty.")
    current: Dict[str, Any] = mapping
    for key in keys[:-1]:
        child = current.setdefault(key, {})
        if not isinstance(child, dict):
            raise TypeError(f"{key} is not a configuration section.")
        current = child
    current[keys[-1]] = value


def iter_leaf_values(
    mapping: Dict[str, Any],
    prefix: Tuple[str, ...] = (),
) -> Iterable[Tuple[Tuple[str, ...], Any]]:
    """Yield all nested scalar/list values with their key path."""
    for key, value in mapping.items():
        path = (*prefix, key)
        if isinstance(value, dict):
            yield from iter_leaf_values(value, path)
        else:
            yield path, value
