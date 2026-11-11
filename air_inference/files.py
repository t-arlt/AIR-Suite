"""Input discovery and safe output-path construction."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from air_core.tasks import get_task_spec

TIFF_SUFFIXES = {".tif", ".tiff"}


def discover_tiffs(
    input_root: str,
    recursive: bool = True,
    excluded_roots: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return TIFF files in deterministic relative-path order."""
    root = os.path.abspath(input_root)
    excluded = {
        os.path.normcase(os.path.abspath(path))
        for path in (excluded_roots or [])
        if path
    }
    iterator = Path(root).rglob("*") if recursive else Path(root).glob("*")
    files: List[str] = []
    for path in iterator:
        if not path.is_file() or path.suffix.lower() not in TIFF_SUFFIXES:
            continue
        lowered_parts = {part.lower() for part in path.parts}
        if "air_results" in lowered_parts:
            continue
        stem_lower = path.stem.lower()
        if stem_lower.endswith(("_gt", "_mask", "_confidence", "_uncertainty")):
            continue
        absolute = os.path.abspath(str(path))
        normalized = os.path.normcase(absolute)
        if any(
            normalized == excluded_root
            or normalized.startswith(excluded_root + os.sep)
            for excluded_root in excluded
        ):
            continue
        files.append(absolute)
    return sorted(files, key=lambda value: os.path.relpath(value, root))


<<<<<<< HEAD
=======

def iter_tiffs(
    input_root: str,
    recursive: bool = True,
    excluded_roots: Optional[Iterable[str]] = None,
) -> Iterable[str]:
    """Yield filtered grayscale TIFF paths without storing the tree in RAM."""
    root = os.path.abspath(input_root)
    excluded = [
        os.path.normcase(os.path.abspath(item))
        for item in (excluded_roots or []) if item
    ]
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(
            item for item in dirs
            if item.lower() != "air_results"
            and not any(
                os.path.normcase(os.path.join(current, item)) == target
                or os.path.normcase(os.path.join(current, item)).startswith(
                    target + os.sep
                )
                for target in excluded
            )
        )
        for filename in sorted(files):
            path = Path(current) / filename
            if path.suffix.lower() not in TIFF_SUFFIXES:
                continue
            if path.stem.lower().endswith(
                ("_gt", "_mask", "_confidence", "_uncertainty")
            ):
                continue
            yield str(path)
        if not recursive:
            break


def count_tiffs(
    input_root: str,
    recursive: bool = True,
    excluded_roots: Optional[Iterable[str]] = None,
) -> int:
    """Count files with a lightweight first pass for progress and ETA."""
    return sum(1 for _ in iter_tiffs(input_root, recursive, excluded_roots))


>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
def task_output_prefix(task: str, configuration: Dict[str, object]) -> str:
    """Return the configured task-specific result prefix."""
    output = configuration.get("output", {})
    if not isinstance(output, dict):
        output = {}
    configured = {
        "denoising": output.get("denoising_prefix"),
        "motion_artifact": output.get("motion_prefix"),
        "ring_artifact": output.get("ring_prefix"),
    }.get(task)
    if configured:
        return str(configured)
    try:
        return get_task_spec(task).output_prefix
    except ValueError:
        return str(output.get("generic_prefix", "restore_"))


def default_output_root(
    input_root: str,
    task: str,
    configuration: Dict[str, object],
    timestamp: Optional[str] = None,
) -> str:
    """Create a safe default result folder inside the input root."""
    output = configuration.get("output", {})
    if not isinstance(output, dict):
        output = {}
    parent_name = str(output.get("default_parent_name", "AIR_results"))
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{task_output_prefix(task, configuration)}{stamp}"
    return os.path.join(os.path.abspath(input_root), parent_name, run_name)


def ensure_safe_output_root(input_root: str, output_root: str) -> str:
    """Validate that results can never overwrite the original input tree."""
    input_abs = os.path.abspath(input_root)
    output_abs = os.path.abspath(output_root)
    if os.path.normcase(input_abs) == os.path.normcase(output_abs):
        raise ValueError("The output root must not equal the input root.")
    os.makedirs(output_abs, exist_ok=True)
    return output_abs


def output_paths_for_image(
    input_path: str,
    input_root: str,
    output_root: str,
) -> Dict[str, str]:
    """Return restored, confidence and preview paths for one input file."""
    relative = os.path.relpath(input_path, input_root)
    target = os.path.join(output_root, relative)
    directory = os.path.dirname(target)
    stem, extension = os.path.splitext(os.path.basename(target))
    os.makedirs(directory, exist_ok=True)
    return {
        "relative_path": relative,
        "restored": os.path.join(directory, f"{stem}{extension}"),
        "confidence": os.path.join(directory, f"{stem}_confidence.tif"),
        "preview": os.path.join(directory, f"{stem}_preview.png"),
    }
