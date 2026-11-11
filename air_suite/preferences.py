"""Persistent launcher preferences stored outside the source tree."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict


DEFAULT_PREFERENCES: Dict[str, Any] = {
<<<<<<< HEAD
=======
    "appearance_mode": "system",
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    "check_environment_on_startup": True,
    "auto_refresh_system_information": True,
    "refresh_interval_seconds": 5.0,
    "keep_launcher_open": True,
}


def preference_path() -> Path:
    """Return the user-writable launcher preference file."""
    override = os.environ.get("AIR_SUITE_PREFERENCES", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".air_suite" / "launcher_preferences.json"


def load_preferences() -> Dict[str, Any]:
    """Load preferences and merge missing values with defaults."""
    values = dict(DEFAULT_PREFERENCES)
    path = preference_path()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return values
    if isinstance(payload, dict):
        for key in DEFAULT_PREFERENCES:
            if key in payload:
                values[key] = payload[key]
    try:
        values["refresh_interval_seconds"] = max(
            1.0,
            min(300.0, float(values["refresh_interval_seconds"])),
        )
    except (TypeError, ValueError):
        values["refresh_interval_seconds"] = 5.0
<<<<<<< HEAD
=======
    if values["appearance_mode"] not in ("system", "dark", "bright"):
        values["appearance_mode"] = "system"
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    return values


def save_preferences(values: Dict[str, Any]) -> Path:
    """Persist validated launcher preferences."""
    payload = dict(DEFAULT_PREFERENCES)
    payload.update(values)
<<<<<<< HEAD
=======
    if payload["appearance_mode"] not in ("system", "dark", "bright"):
        payload["appearance_mode"] = "system"
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    payload["check_environment_on_startup"] = bool(
        payload["check_environment_on_startup"]
    )
    payload["auto_refresh_system_information"] = bool(
        payload["auto_refresh_system_information"]
    )
    payload["keep_launcher_open"] = bool(payload["keep_launcher_open"])
    payload["refresh_interval_seconds"] = max(
        1.0,
        min(300.0, float(payload["refresh_interval_seconds"])),
    )
    path = preference_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    return path
