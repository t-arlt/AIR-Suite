"""Checkpoint provenance, manifests and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from air_core.normalization import NormalizationPolicy
from air_core.tasks import get_task_spec
from air_core.version import PROVENANCE_SCHEMA_VERSION, SUITE_VERSION


def sha256_file(path: str, short: bool = False) -> str:
    """Return a streaming SHA-256 checksum."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    return value[:16] if short else value


def state_dict_signature(state_dict: Mapping[str, Any]) -> str:
    """Hash parameter names, shapes and dtypes, not source formatting."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name]
        shape = tuple(int(item) for item in getattr(value, "shape", ()))
        dtype = str(getattr(value, "dtype", "unknown"))
        digest.update(f"{name}|{shape}|{dtype}\n".encode("utf-8"))
    return digest.hexdigest()


def dataset_manifest_hash(records: Iterable[Any]) -> str:
    """Hash stable sample identifiers without reading large TIFF payloads."""
    digest = hashlib.sha256()
    values = []
    for record in records:
        if isinstance(record, dict):
            identifier = record.get("identifier") or record.get("id")
            image_path = record.get("image_path") or record.get("image")
            gt_path = record.get("gt_path") or record.get("gt")
        else:
            identifier = getattr(record, "identifier", "")
            image_path = getattr(record, "image_path", "")
            gt_path = getattr(record, "gt_path", "")
        values.append(
            "|".join(
                (
                    str(identifier or ""),
                    os.path.normcase(os.path.abspath(str(image_path or ""))),
                    os.path.normcase(os.path.abspath(str(gt_path or ""))),
                )
            )
        )
    for value in sorted(values):
        digest.update(value.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _git_commit(root: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return ""


def environment_snapshot(
    torch_module: Optional[Any] = None,
    root: Optional[str] = None,
) -> Dict[str, Any]:
    """Return compact software and platform provenance."""
    snapshot: Dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_commit": _git_commit(root or os.getcwd()),
    }
    if torch_module is not None:
        snapshot.update(
            {
                "torch": str(getattr(torch_module, "__version__", "")),
                "cuda_runtime": str(
                    getattr(getattr(torch_module, "version", None), "cuda", "")
                ),
                "cudnn": (
                    int(torch_module.backends.cudnn.version() or 0)
                    if hasattr(torch_module, "backends")
                    else 0
                ),
            }
        )
    return snapshot


def build_checkpoint_provenance(
    *,
    task: str,
    network: Any,
    loss: Any,
    model_state: Mapping[str, Any],
    configuration: Dict[str, Any],
    batch_per_gpu: int,
    round_context: Dict[str, Any],
    dataset_count: int,
    dataset_hash: str,
    torch_module: Any,
) -> Dict[str, Any]:
    """Build the common provenance block embedded in every checkpoint."""
    task_spec = get_task_spec(task)
    generator = round_context.get("generator", {})
    training_normalization = NormalizationPolicy.from_trainer_configuration(
        configuration,
        use_real_preview=False,
    )
    preview_normalization = NormalizationPolicy.from_trainer_configuration(
        configuration,
        use_real_preview=True,
    )
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "suite_version": SUITE_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task_spec": task_spec.to_dict(),
        "network": {
            "name": network.name,
            "display_name": network.display_name,
            "version": network.version,
            "file": os.path.basename(network.path),
            "file_hash": network.file_hash,
            "architecture_signature": state_dict_signature(model_state),
        },
        "loss": {
            "name": loss.name,
            "display_name": loss.display_name,
            "version": loss.version,
            "file": os.path.basename(loss.path),
            "file_hash": loss.file_hash,
            "parameters": configuration.get("loss", {})
            .get("parameters", {})
            .get(loss.name, {}),
        },
        "generator": dict(generator) if isinstance(generator, dict) else {},
        "normalization": {
            "training": training_normalization.to_dict(),
            "real_preview": preview_normalization.to_dict(),
            "inference": training_normalization.to_dict(),
        },
        "training": {
            "seed": int(configuration.get("application", {}).get("seed", 0)),
            "dataset_count": int(dataset_count),
            "dataset_manifest_hash": dataset_hash,
            "base_channels": int(configuration["training"]["base_channels"]),
            "patch_size": int(configuration["training"]["patch_size"]),
            "batch_per_gpu": int(batch_per_gpu),
            "round_context": dict(round_context),
        },
        "environment": environment_snapshot(torch_module),
    }


def manifest_path(checkpoint_path: str) -> str:
    """Return the sidecar path for one checkpoint."""
    return f"{checkpoint_path}.manifest.json"


def write_manifest(checkpoint_path: str, checkpoint: Dict[str, Any]) -> str:
    """Atomically write a human-readable checkpoint sidecar."""
    provenance = checkpoint.get("provenance", {})
    manifest = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "suite_version": SUITE_VERSION,
        "checkpoint_file": os.path.basename(checkpoint_path),
        "checkpoint_hash": sha256_file(checkpoint_path),
        "task": checkpoint.get("task", ""),
        "network_name": checkpoint.get("network_name", ""),
        "loss_name": checkpoint.get("loss_name", ""),
        "epoch": checkpoint.get("epoch", 0),
        "best_validation": checkpoint.get("best_validation"),
        "last_validation": checkpoint.get("last_validation"),
        "history": checkpoint.get("history", {}),
        "normalization_policy": checkpoint.get("normalization_policy", {}),
        "provenance": provenance,
        "saved_at": checkpoint.get("saved_at", ""),
    }
    path = manifest_path(checkpoint_path)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    os.replace(temporary, path)
    return path


def load_manifest(checkpoint_path: str) -> Dict[str, Any]:
    """Load a sidecar manifest when available."""
    path = manifest_path(checkpoint_path)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}
