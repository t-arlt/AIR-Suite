"""Project, dataset and output path helpers."""

from __future__ import annotations

import os
from typing import Dict

from air_core.paths import suite_root


def project_root() -> str:
    """Return the directory containing ``run_trainer.py``."""
    return suite_root()


def default_parameter_file() -> str:
    """Return the standard parameter file path."""
    return os.path.join(project_root(), "config", "trainer_parameters.json")


def plugin_root() -> str:
    """Return the built-in plugin root."""
    return os.path.join(project_root(), "air_trainer", "plugins")


def documentation_root() -> str:
    """Return the documentation directory."""
    return os.path.join(project_root(), "docs")


def build_output_paths(work_root: str, task: str) -> Dict[str, str]:
    """Build task-specific outputs and generated dataset paths."""
    task_root = os.path.join(os.path.abspath(work_root), task)
    dataset_root = os.path.join(task_root, "dataset")
    return {
        "work": task_root,
        "dataset": dataset_root,
        "images": os.path.join(dataset_root, "IMAGES"),
        "gt": os.path.join(dataset_root, "GT"),
        "mask": os.path.join(dataset_root, "MASK"),
        "json": os.path.join(dataset_root, "JSON"),
        "checkpoints": os.path.join(task_root, "checkpoints"),
        "logs": os.path.join(task_root, "logs"),
        "previews": os.path.join(task_root, "previews"),
        "cache": os.path.join(task_root, "cache"),
    }


def build_dataset_paths(dataset_root: str) -> Dict[str, str]:
    """Build the conventional IMAGE/GT/MASK/JSON dataset structure."""
    root = os.path.abspath(dataset_root)
    return {
        "dataset": root,
        "images": os.path.join(root, "IMAGES"),
        "gt": os.path.join(root, "GT"),
        "mask": os.path.join(root, "MASK"),
        "json": os.path.join(root, "JSON"),
    }


def ensure_directories(paths: Dict[str, str]) -> None:
    """Create every path in a path mapping."""
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
