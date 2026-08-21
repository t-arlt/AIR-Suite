"""Portable checks for AIR Suite launcher diagnostics."""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from air_suite.environment import (
    STATUS_MISSING,
    STATUS_OK,
    STATUS_WARNING,
    collect_system_snapshot,
    format_system_snapshot,
    inspect_environment,
)
from air_suite.preferences import DEFAULT_PREFERENCES


def main() -> int:
    rows = inspect_environment()
    names = {row.component for row in rows}
    required = {
        "Python",
        "NumPy",
        "Pillow",
        "SciPy",
        "Matplotlib",
        "tifffile",
        "psutil",
        "Numba",
        "PyTorch",
        "torchvision",
        "NVIDIA CUDA driver",
    }
    if not required.issubset(names):
        raise RuntimeError(f"Missing launcher checks: {sorted(required - names)}")
    allowed = {STATUS_OK, STATUS_WARNING, STATUS_MISSING}
    if any(row.status not in allowed for row in rows):
        raise RuntimeError("Unexpected launcher status value.")

    snapshot = collect_system_snapshot()
    text = format_system_snapshot(snapshot)
    for token in ("CPU", "System memory", "Available", "Free", "NVIDIA GPUs"):
        if token not in text:
            raise RuntimeError(f"System summary token missing: {token}")

    for key in (
        "check_environment_on_startup",
        "auto_refresh_system_information",
        "refresh_interval_seconds",
        "keep_launcher_open",
    ):
        if key not in DEFAULT_PREFERENCES:
            raise RuntimeError(f"Preference missing: {key}")
    print("AIR Suite launcher environment test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
