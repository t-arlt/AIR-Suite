"""Checkpoint discovery, provenance extraction and transparent ranking."""

from __future__ import annotations

import ast
import math
import multiprocessing as mp
import os
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from air_core.paths import plugin_root, suite_root
from air_core.plugin_registry import (
    PluginRecord,
    discover_all_plugins,
    import_plugin_module,
)
from air_core.provenance import load_manifest, sha256_file, state_dict_signature
from air_core.selection import rank_with_profile, selection_scores
from air_core.tasks import get_task_spec


@dataclass(frozen=True)
class ModelRecord:
    """Normalized metadata extracted from one AIR Trainer checkpoint."""

    checkpoint_path: str
    model_id: str
    task: str
    task_display_name: str
    network_name: str
    network_display_name: str
    network_path: str
    network_hash: str
    checkpoint_network_hash: str
    architecture_signature: str
    current_architecture_signature: str
    compatibility_status: str
    loss_name: str
    loss_display_name: str
    loss_hash: str
    generator_name: str
    generator_hash: str
    epoch: int
    validation_loss: float
    last_validation: float
    psnr: float
    ssim: float
    mae: float
    edge_error: float
    gradient_error: float
    mask_dice: float
    batch_per_gpu: int
    base_channels: int
    patch_size: int
    input_multiple: int
    normalization_policy: Dict[str, Any]
    dataset_count: int
    dataset_manifest_hash: str
    saved_at: str
    application_version: str
    suite_version: str
    provenance_schema_version: str
    checkpoint_type: str
    file_size_bytes: int
    file_hash: str
    selection_profile: str = "general"
    selection_score: float = 0.0

    @property
    def valid_metric(self) -> bool:
        """Return whether validation loss is finite."""
        return math.isfinite(self.validation_loss)

    @property
    def loadable(self) -> bool:
        """Return whether the current network implementation is compatible."""
        return self.compatibility_status in {
            "exact",
            "architecture-compatible",
            "legacy-compatible",
        }

    @property
    def label(self) -> str:
        """Return a concise model-browser label."""
        value = (
            f"{self.validation_loss:.6f}"
            if self.valid_metric
            else "n/a"
        )
        return (
            f"{self.network_display_name} · score {self.selection_score:.3f} · "
            f"val {value} · epoch {self.epoch}"
        )

    def with_selection(
        self,
        profile_name: str,
        score: float,
    ) -> "ModelRecord":
        """Return a copy carrying one ranking profile and score."""
        return replace(
            self,
            selection_profile=profile_name,
            selection_score=float(score),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a multiprocessing-safe dictionary."""
        return {
            key: getattr(self, key)
            for key in self.__dataclass_fields__
        }

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "ModelRecord":
        """Rebuild a record from a process payload."""
        return cls(**value)


def _latest_metric(history: Dict[str, Any], key: str) -> float:
    values = history.get(key, []) if isinstance(history, dict) else []
    if not isinstance(values, (list, tuple)) or not values:
        return float("nan")
    try:
        return float(values[-1])
    except (TypeError, ValueError):
        return float("nan")


def _checkpoint_type(path: str) -> str:
    name = os.path.basename(path).lower()
    if name == "best_model.pt":
        return "best"
    if name == "latest_checkpoint.pt":
        return "latest"
    return "checkpoint"


def _plugin_input_multiple(path: str) -> int:
    """Read input_multiple from literal PLUGIN_INFO without importing torch."""
    try:
        source = Path(path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=path)
        for node in tree.body:
            target = None
            value = None
            if isinstance(node, ast.AnnAssign):
                target = node.target
                value = node.value
            elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                value = node.value
            if (
                isinstance(target, ast.Name)
                and target.id == "PLUGIN_INFO"
                and value is not None
            ):
                info = ast.literal_eval(value)
                return max(1, int(info.get("input_multiple", 32)))
    except Exception:
        pass
    return 32


def _network_mapping() -> Dict[str, PluginRecord]:
    networks = discover_all_plugins([suite_root(), plugin_root()])[1]
    return {record.name: record for record in networks}


def _state_shapes(state: Dict[str, Any]) -> Dict[str, Tuple[int, ...]]:
    return {
        str(name): tuple(int(item) for item in getattr(value, "shape", ()))
        for name, value in state.items()
    }


def _current_architecture(
    plugin: PluginRecord,
    base_channels: int,
) -> Tuple[str, Dict[str, Tuple[int, ...]]]:
    module = import_plugin_module(plugin.path, "model_scan_network")
    model = module.build_model(
        input_channels=1,
        output_channels=2,
        base_channels=int(base_channels),
    )
    state = model.state_dict()
    return state_dict_signature(state), _state_shapes(state)


def _compatibility(
    plugin: Optional[PluginRecord],
    checkpoint_hash: str,
    checkpoint_signature: str,
    checkpoint_state: Dict[str, Any],
    base_channels: int,
) -> Tuple[str, str]:
    """Compare semantic architecture, not source formatting alone."""
    if plugin is None:
        return "missing-plugin", ""
    if checkpoint_hash and checkpoint_hash == plugin.file_hash:
        current_signature, _shapes = _current_architecture(
            plugin,
            base_channels,
        )
        return "exact", current_signature
    try:
        current_signature, current_shapes = _current_architecture(
            plugin,
            base_channels,
        )
        checkpoint_shapes = _state_shapes(checkpoint_state)
        if checkpoint_signature and checkpoint_signature == current_signature:
            return "architecture-compatible", current_signature
        if checkpoint_shapes == current_shapes:
            return "legacy-compatible", current_signature
        return "incompatible", current_signature
    except Exception:
        return "unknown", ""


def _normalization_policy(
    checkpoint: Dict[str, Any],
    provenance: Dict[str, Any],
) -> Dict[str, Any]:
    direct = checkpoint.get("normalization_policy")
    if isinstance(direct, dict) and direct:
        return dict(direct)
    normalization = provenance.get("normalization", {})
    if isinstance(normalization, dict):
        training = normalization.get("training")
        if isinstance(training, dict) and training:
            return dict(training)
        inference = normalization.get("inference")
        if isinstance(inference, dict) and inference:
            return dict(inference)
        preview = normalization.get("real_preview")
        if isinstance(preview, dict) and preview:
            return dict(preview)
    return {}


def _scan_worker(root: str, connection: Any) -> None:
    """Load checkpoint metadata in a disposable CPU-only process."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    records: List[Dict[str, Any]] = []
    errors: List[str] = []
    try:
        import torch

        networks = _network_mapping()
        losses = {
            record.name: record
            for record in discover_all_plugins(
                [suite_root(), plugin_root()]
            )[2]
        }
        candidates = sorted(
            path
            for path in Path(root).rglob("*.pt")
            if path.is_file() and path.name.lower() != "pretrial.pt"
        )
        for candidate in candidates:
            path = os.path.abspath(str(candidate))
            try:
                try:
                    checkpoint = torch.load(
                        path,
                        map_location="cpu",
                        weights_only=False,
                    )
                except TypeError:
                    checkpoint = torch.load(path, map_location="cpu")
                if not isinstance(checkpoint, dict):
                    raise TypeError("Checkpoint is not a dictionary.")
                network_name = str(
                    checkpoint.get("network_name", "")
                ).strip()
                if not network_name:
                    raise ValueError("network_name is missing.")
                plugin = networks.get(network_name)
                display_name = (
                    plugin.display_name if plugin else network_name
                )
                network_path = plugin.path if plugin else ""
                current_hash = plugin.file_hash if plugin else ""
                state = checkpoint.get("model_state", {})
                if not isinstance(state, dict):
                    raise TypeError("model_state is not a dictionary.")
                provenance = checkpoint.get("provenance", {})
                if not isinstance(provenance, dict):
                    provenance = {}
                manifest = load_manifest(path)
                if not provenance and isinstance(manifest, dict):
                    value = manifest.get("provenance", {})
                    provenance = value if isinstance(value, dict) else {}
                network_provenance = provenance.get("network", {})
                if not isinstance(network_provenance, dict):
                    network_provenance = {}
                base_channels = int(checkpoint.get("base_channels", 32))
                checkpoint_network_hash = str(
                    checkpoint.get(
                        "network_hash",
                        network_provenance.get("file_hash", ""),
                    )
                )
                architecture_signature = str(
                    network_provenance.get(
                        "architecture_signature",
                        state_dict_signature(state),
                    )
                )
                compatibility, current_signature = _compatibility(
                    plugin,
                    checkpoint_network_hash,
                    architecture_signature,
                    state,
                    base_channels,
                )
                history = checkpoint.get("history", {})
                best_validation = float(
                    checkpoint.get(
                        "best_validation",
                        checkpoint.get("last_validation", float("inf")),
                    )
                )
                last_validation = float(
                    checkpoint.get("last_validation", best_validation)
                )
                task = str(checkpoint.get("task", "unknown"))
                try:
                    task_display = get_task_spec(task).display_name
                except ValueError:
                    task_display = task.replace("_", " ").title()
                loss_name = str(checkpoint.get("loss_name", "unknown"))
                loss_record = losses.get(loss_name)
                loss_provenance = provenance.get("loss", {})
                if not isinstance(loss_provenance, dict):
                    loss_provenance = {}
                generator = provenance.get("generator", {})
                if not isinstance(generator, dict):
                    generator = {}
                training = provenance.get("training", {})
                if not isinstance(training, dict):
                    training = {}
                file_hash = sha256_file(path)
                record = ModelRecord(
                    checkpoint_path=path,
                    model_id=file_hash[:16],
                    task=task,
                    task_display_name=task_display,
                    network_name=network_name,
                    network_display_name=display_name,
                    network_path=network_path,
                    network_hash=current_hash,
                    checkpoint_network_hash=checkpoint_network_hash,
                    architecture_signature=architecture_signature,
                    current_architecture_signature=current_signature,
                    compatibility_status=compatibility,
                    loss_name=loss_name,
                    loss_display_name=(
                        loss_record.display_name
                        if loss_record
                        else str(loss_provenance.get("display_name", loss_name))
                    ),
                    loss_hash=str(
                        checkpoint.get(
                            "loss_hash",
                            loss_provenance.get("file_hash", ""),
                        )
                    ),
                    generator_name=str(generator.get("name", "")),
                    generator_hash=str(generator.get("file_hash", "")),
                    epoch=int(checkpoint.get("epoch", 0)),
                    validation_loss=best_validation,
                    last_validation=last_validation,
                    psnr=_latest_metric(history, "psnr"),
                    ssim=_latest_metric(history, "ssim"),
                    mae=_latest_metric(history, "mae"),
                    edge_error=_latest_metric(history, "edge_error"),
                    gradient_error=_latest_metric(
                        history,
                        "gradient_error",
                    ),
                    mask_dice=_latest_metric(history, "mask_dice"),
                    batch_per_gpu=int(checkpoint.get("batch_per_gpu", 1)),
                    base_channels=base_channels,
                    patch_size=int(checkpoint.get("patch_size", 512)),
                    input_multiple=(
                        _plugin_input_multiple(plugin.path)
                        if plugin
                        else 32
                    ),
                    normalization_policy=_normalization_policy(
                        checkpoint,
                        provenance,
                    ),
                    dataset_count=int(training.get("dataset_count", 0)),
                    dataset_manifest_hash=str(
                        training.get("dataset_manifest_hash", "")
                    ),
                    saved_at=str(
                        checkpoint.get(
                            "saved_at",
                            datetime.fromtimestamp(
                                os.path.getmtime(path)
                            ).isoformat(timespec="seconds"),
                        )
                    ),
                    application_version=str(
                        checkpoint.get("application_version", "")
                    ),
                    suite_version=str(provenance.get("suite_version", "")),
                    provenance_schema_version=str(
                        provenance.get("schema_version", "legacy")
                    ),
                    checkpoint_type=_checkpoint_type(path),
                    file_size_bytes=os.path.getsize(path),
                    file_hash=file_hash,
                )
                records.append(record.to_dict())
            except Exception as exc:
                errors.append(
                    f"{path}: {type(exc).__name__}: {exc}"
                )
        connection.send({"records": records, "errors": errors})
    except BaseException as exc:
        connection.send(
            {
                "records": [],
                "errors": [f"{type(exc).__name__}: {exc}"],
            }
        )
    finally:
        connection.close()


def rank_models(
    records: Sequence[ModelRecord],
    selection_profile: str = "general",
) -> List[ModelRecord]:
    """Rank models by task and a transparent multi-metric profile."""
    scores = selection_scores(records, selection_profile)
    scored = [
        record.with_selection(
            selection_profile,
            scores.get(record.model_id, 0.0),
        )
        for record in records
    ]
    return list(rank_with_profile(scored, selection_profile))


def scan_models(
    root: str,
    timeout_seconds: float = 180.0,
    selection_profile: str = "general",
) -> Tuple[List[ModelRecord], List[str]]:
    """Discover AIR checkpoints without importing torch in the caller."""
    absolute = os.path.abspath(root)
    if not os.path.isdir(absolute):
        return [], [f"Model root does not exist: {absolute}"]
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_scan_worker,
        args=(absolute, child),
        name="air-model-scanner",
    )
    process.start()
    child.close()
    payload: Dict[str, Any]
    try:
        if not parent.poll(timeout_seconds):
            process.terminate()
            process.join(timeout=5.0)
            return [], ["Model scan timed out."]
        payload = parent.recv()
    finally:
        parent.close()
    process.join(timeout=10.0)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
    records = [
        ModelRecord.from_dict(item)
        for item in payload.get("records", [])
    ]
    errors = [str(item) for item in payload.get("errors", [])]
    return rank_models(records, selection_profile), errors


def best_model(
    records: Sequence[ModelRecord],
    task: Optional[str] = None,
    selection_profile: str = "general",
) -> Optional[ModelRecord]:
    """Return the highest-scoring compatible model for one task."""
    candidates = [
        record
        for record in records
        if task in (None, "all", record.task) and record.loadable
    ]
    if not candidates:
        return None
    ranked = rank_models(candidates, selection_profile)
    return ranked[0] if ranked else None
