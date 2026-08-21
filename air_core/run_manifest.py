"""Reproducible inference-run manifests and file provenance."""

from __future__ import annotations

import copy
import json
import os
import platform
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

from air_core.provenance import environment_snapshot, sha256_file
from air_core.version import SUITE_VERSION


def new_run_id() -> str:
    """Return a compact globally unique run identifier."""
    return uuid.uuid4().hex


def write_json_atomic(path: str, data: Dict[str, Any]) -> None:
    """Atomically write one JSON object."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    os.replace(temporary, path)


def build_run_manifest(
    *,
    run_id: str,
    input_root: str,
    output_root: str,
    model_record: Dict[str, Any],
    configuration: Dict[str, Any],
    gpu_ids: list[int],
    file_count: int,
    selection_profile: str,
) -> Dict[str, Any]:
    """Create the initial manifest before the worker starts."""
    return {
        "schema_version": "1.0.0",
        "suite_version": SUITE_VERSION,
        "run_id": run_id,
        "status": "running",
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "finished_at": "",
        "input_root": os.path.abspath(input_root),
        "output_root": os.path.abspath(output_root),
        "file_count": int(file_count),
        "processed": 0,
        "skipped": 0,
        "failed": 0,
        "selection_profile": selection_profile,
        "gpu_ids": list(gpu_ids),
        "model": copy.deepcopy(model_record),
        "configuration": copy.deepcopy(configuration),
        "environment": environment_snapshot(root=os.getcwd()),
        "host": {
            "node": platform.node(),
            "platform": platform.platform(),
        },
    }


def update_manifest(
    path: str,
    manifest: Dict[str, Any],
    *,
    status: Optional[str] = None,
    processed: Optional[int] = None,
    skipped: Optional[int] = None,
    failed: Optional[int] = None,
) -> None:
    """Update mutable run fields and persist atomically."""
    if status is not None:
        manifest["status"] = status
    if processed is not None:
        manifest["processed"] = int(processed)
    if skipped is not None:
        manifest["skipped"] = int(skipped)
    if failed is not None:
        manifest["failed"] = int(failed)
    if status in {"complete", "stopped", "failed"}:
        manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_json_atomic(path, manifest)


def optional_file_hash(path: str, enabled: bool) -> str:
    """Hash a file when provenance hashing is enabled."""
    if not enabled or not path or not os.path.isfile(path):
        return ""
    return sha256_file(path)
