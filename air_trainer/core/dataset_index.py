"""Index complete TIFF image/target pairs from one or more datasets."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class SampleRecord:
    """One trainable image, target, optional mask and metadata file."""

    identifier: str
    image_path: str
    target_path: str
    mask_path: str = ""
    json_path: str = ""
    source: str = ""


def _tiff_files(root: str) -> Iterable[str]:
    if not root or not os.path.isdir(root):
        return []
    paths: List[str] = []
    for directory, _subdirectories, filenames in os.walk(root):
        for filename in filenames:
            if filename.lower().endswith((".tif", ".tiff")):
                paths.append(os.path.join(directory, filename))
    return sorted(paths)


def _first_existing(candidates: Sequence[str]) -> str:
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return ""


def _relative_identifier(image_path: str, images_root: str) -> str:
    relative = os.path.relpath(image_path, images_root)
    stem, _extension = os.path.splitext(relative)
    return stem.replace("\\", "/")


def _pair_candidates(
    root: str,
    identifier: str,
    suffix: str,
) -> List[str]:
    if not root:
        return []
    native = identifier.replace("/", os.sep)
    directory = os.path.dirname(native)
    basename = os.path.basename(native)
    return [
        os.path.join(root, directory, f"{basename}{suffix}.tif"),
        os.path.join(root, directory, f"{basename}{suffix}.tiff"),
        os.path.join(root, directory, f"{basename}.tif"),
        os.path.join(root, directory, f"{basename}.tiff"),
    ]


def scan_training_records(dataset_paths: Dict[str, str]) -> List[SampleRecord]:
    """Find complete IMAGE/GT pairs, recursively preserving subfolders."""
    images_root = dataset_paths["images"]
    target_root = dataset_paths["gt"]
    mask_root = dataset_paths.get("mask", "")
    json_root = dataset_paths.get("json", "")
    records: List[SampleRecord] = []
    for image_path in _tiff_files(images_root):
        identifier = _relative_identifier(image_path, images_root)
        target_path = _first_existing(
            _pair_candidates(target_root, identifier, "_GT")
        )
        if not target_path:
            continue
        mask_path = _first_existing(
            _pair_candidates(mask_root, identifier, "_MASK")
        )
        native = identifier.replace("/", os.sep)
        json_path = os.path.join(json_root, f"{native}.json")
        if not os.path.isfile(json_path):
            json_path = ""
        records.append(
            SampleRecord(
                identifier=identifier,
                image_path=image_path,
                target_path=target_path,
                mask_path=mask_path,
                json_path=json_path,
            )
        )
    return sorted(records, key=lambda item: item.identifier)


def scan_training_sources(
    sources: Sequence[Dict[str, Any]],
) -> List[SampleRecord]:
    """Merge several datasets while keeping identifiers collision-safe.

    Each source mapping must contain ``paths`` and may contain ``label``.
    A stable source prefix is added to the record identifier. The file paths
    remain unchanged, so existing data is never copied or modified.
    """
    merged: List[SampleRecord] = []
    used_identifiers: set[str] = set()
    for source_index, source in enumerate(sources):
        paths = source.get("paths")
        if not isinstance(paths, dict):
            continue
        raw_label = str(source.get("label", f"source_{source_index}"))
        label = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_label).strip("_")
        if not label:
            label = f"source_{source_index}"
        for record in scan_training_records(paths):
            candidate = f"{label}::{record.identifier}"
            duplicate = 1
            while candidate in used_identifiers:
                duplicate += 1
                candidate = (
                    f"{label}_{duplicate}::{record.identifier}"
                )
            used_identifiers.add(candidate)
            merged.append(
                replace(
                    record,
                    identifier=candidate,
                    source=label,
                )
            )
    return sorted(merged, key=lambda item: item.identifier)


def stable_fraction(text: str) -> float:
    """Map text deterministically to [0, 1)."""
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    integer = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return integer / float(2**64)


def sample_group(identifier: str) -> str:
    """Group slices/images from one generated series for split integrity."""
    match = re.search(r"(.+sample_\d+)", identifier)
    return match.group(1) if match else identifier


def split_records(
    records: Sequence[SampleRecord],
    validation_fraction: float,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    """Create a deterministic group-level train/validation split."""
    groups: Dict[str, List[SampleRecord]] = {}
    for record in records:
        groups.setdefault(sample_group(record.identifier), []).append(record)
    group_names = sorted(groups)
    if len(group_names) >= 2:
        validation_groups = {
            group
            for group in group_names
            if stable_fraction(group) < validation_fraction
        }
        if not validation_groups:
            validation_groups = {group_names[0]}
        if len(validation_groups) == len(group_names):
            validation_groups.remove(group_names[-1])
        training: List[SampleRecord] = []
        validation: List[SampleRecord] = []
        for group, members in groups.items():
            destination = validation if group in validation_groups else training
            destination.extend(members)
        return training, validation
    ordered = sorted(records, key=lambda item: item.identifier)
    validation_count = max(
        1,
        int(round(len(ordered) * max(0.01, validation_fraction))),
    )
    validation_count = min(validation_count, max(1, len(ordered) - 1))
    return ordered[validation_count:], ordered[:validation_count]


def next_sample_index(images_dir: str) -> int:
    """Return the next free generated sample index."""
    expression = re.compile(r"sample_(\d+)")
    maximum = -1
    for path in _tiff_files(images_dir):
        match = expression.search(os.path.basename(path))
        if match:
            maximum = max(maximum, int(match.group(1)))
    return maximum + 1
