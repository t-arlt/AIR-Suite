"""Path helpers for AIR Inference Studio."""

from __future__ import annotations

import os

from air_core.paths import suite_root


def default_parameter_file() -> str:
    """Return the project parameter file or a writable user fallback."""
    project_file = os.path.join(
        suite_root(),
        "config",
        "inference_parameters.json",
    )
    if os.path.isfile(project_file) or os.access(
        os.path.dirname(project_file),
        os.W_OK,
    ):
        return project_file
    return os.path.join(
        os.path.expanduser("~"),
        ".air_suite",
        "inference_parameters.json",
    )


def inference_icon_path() -> str:
    """Return the external inference application icon."""
    return os.path.join(suite_root(), "air_inference", "assets", "icon.png")


def documentation_root() -> str:
    """Return the shared AIR Suite documentation directory."""
    return os.path.join(suite_root(), "docs")
