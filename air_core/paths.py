"""Shared project and plug-in path helpers."""

from __future__ import annotations

import os


def suite_root() -> str:
    """Return the repository root that contains ``run_suite.py``."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def plugin_root() -> str:
    """Return the single built-in plug-in root used by both applications."""
    return os.path.join(suite_root(), "air_trainer", "plugins")


def documentation_root() -> str:
    """Return the shared HTML documentation directory."""
    return os.path.join(suite_root(), "docs")


def trainer_parameter_file() -> str:
    """Return the standard AIR Trainer parameter file."""
    return os.path.join(suite_root(), "config", "trainer_parameters.json")


def inference_parameter_file() -> str:
    """Return the standard AIR Inference parameter file."""
    return os.path.join(suite_root(), "config", "inference_parameters.json")
