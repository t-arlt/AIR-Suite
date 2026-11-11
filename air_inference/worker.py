"""Isolated CPU/CUDA inference worker for recursive TIFF processing."""

from __future__ import annotations

import json
import os
import platform
import time
import traceback
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _set_process_environment(gpu_ids: Sequence[int]) -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(item) for item in gpu_ids)


def failure_reason(error: BaseException) -> str:
    """Classify a worker failure for safe process-level retry handling."""
    text = str(error).lower()
    if "out of memory" in text:
        return "oom"
    tokens = (
        "cuda error",
        "cublas",
        "cudnn",
        "device-side assert",
        "launch failure",
        "unspecified launch failure",
        "illegal memory access",
    )
    if any(token in text for token in tokens):
        return "cuda_error"
    return "error"


def _safe_put(queue: Any, message_type: str, payload: Any) -> None:
    try:
        queue.put((message_type, payload))
    except Exception:
        pass


def _load_json(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _normalization_settings(
    configuration: Dict[str, Any],
    record: Dict[str, Any],
) -> Tuple[str, float, float, bool, str]:
    """Resolve preprocessing, preferring the checkpoint contract."""
    from air_core.normalization import NormalizationPolicy

    inference = configuration["inference"]
    source = str(inference.get("normalization_source", "checkpoint"))
    fallback = NormalizationPolicy(
        mode=str(inference.get("normalization", "percentile")),
        percentile_low=float(inference.get("percentile_low", 0.5)),
        percentile_high=float(inference.get("percentile_high", 99.5)),
        reinterpret_signed_8bit_as_uint8=bool(
            inference.get("reinterpret_signed_8bit_as_uint8", True)
        ),
        source="inference_override",
    )
    checkpoint_policy = NormalizationPolicy.from_dict(
        record.get("normalization_policy"),
        fallback=fallback,
    )
    if source != "override" and record.get("normalization_policy"):
        policy = checkpoint_policy
    else:
        policy = fallback
    return (
        policy.mode,
        policy.percentile_low,
        policy.percentile_high,
        policy.reinterpret_signed_8bit_as_uint8,
        policy.source,
    )


def _load_model(
    torch: Any,
    record: Dict[str, Any],
    gpu_ids: Sequence[int],
    configuration: Dict[str, Any],
) -> Tuple[Any, Any, bool, int]:
    from air_core.plugin_registry import import_plugin_module
    from air_core.model_state import strip_module_prefix
    from air_inference.processing.tiling import checkpoint_model_requirements

    network_path = str(record.get("network_path", ""))
    if not network_path or not os.path.isfile(network_path):
        raise FileNotFoundError(
            "The network plug-in required by the checkpoint was not found."
        )
    compatibility = str(
        record.get("compatibility_status", "unknown")
    )
    policy = str(
        configuration.get("model_selection", {}).get(
            "network_compatibility",
            "architecture",
        )
    ).lower()
    if compatibility in {"missing-plugin", "incompatible"}:
        raise RuntimeError(
            "The current network plug-in is not architecture-compatible "
            "with the selected training checkpoint."
        )
    if policy == "strict" and compatibility != "exact":
        raise RuntimeError(
            "Strict compatibility requires an exact network plug-in hash."
        )
    module = import_plugin_module(network_path, "air_inference_network")
    requirements = checkpoint_model_requirements(module)
    model = module.build_model(
        input_channels=1,
        output_channels=2,
        base_channels=int(record.get("base_channels", 32)),
    )
    checkpoint_path = str(record["checkpoint_path"])
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if str(checkpoint.get("task", record.get("task"))) != str(
        record.get("task")
    ):
        raise RuntimeError("Checkpoint task metadata is inconsistent.")
    model.load_state_dict(
        strip_module_prefix(checkpoint["model_state"]),
        strict=True,
    )
    use_cuda = bool(gpu_ids) and torch.cuda.is_available()
    amp_enabled = use_cuda and bool(configuration["hardware"].get("use_amp"))
    if use_cuda:
        torch.cuda.set_device(0)
        allow_tf32 = bool(configuration["hardware"].get("allow_tf32", True))
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        except Exception:
            pass
        device = torch.device("cuda:0")
        model = model.to(device)
        active_model: Any = model
        visible = torch.cuda.device_count()
        if visible > 1:
            active_model = torch.nn.DataParallel(
                model,
                device_ids=list(range(visible)),
                output_device=0,
            )
    else:
        device = torch.device("cpu")
        active_model = model.to(device)
    return active_model, device, amp_enabled, int(
        requirements["input_multiple"]
    )


def _reference_path(input_path: str, input_root: str) -> Optional[str]:
    directory = os.path.dirname(input_path)
    stem, extension = os.path.splitext(os.path.basename(input_path))
    direct = os.path.join(directory, f"{stem}_GT{extension}")
    if os.path.isfile(direct):
        return direct
    relative = os.path.relpath(input_path, input_root)
    parts = relative.split(os.sep)
    if parts and parts[0].upper() == "IMAGES":
        candidate = os.path.join(
            input_root,
            "GT",
            *parts[1:-1],
            f"{stem}_GT{extension}",
        )
        if os.path.isfile(candidate):
            return candidate
    return None


def _confidence_output(
    confidence: np.ndarray,
    configuration: Dict[str, Any],
) -> np.ndarray:
    dtype = str(configuration["output"].get("confidence_dtype", "uint16"))
    clipped = np.clip(confidence, 0.0, 1.0)
    if dtype == "float32":
        return clipped.astype(np.float32)
    if dtype == "uint8":
        return np.rint(clipped * 255.0).astype(np.uint8)
    return np.rint(clipped * 65535.0).astype(np.uint16)


def _process_one(
    torch: Any,
    model: Any,
    device: Any,
    amp_enabled: bool,
    input_path: str,
    input_root: str,
    output_paths: Dict[str, str],
    record: Dict[str, Any],
    configuration: Dict[str, Any],
    batch_per_gpu: int,
    gpu_ids: Sequence[int],
    input_multiple: int,
    stop_event: Any,
    preview_only: bool,
) -> Dict[str, Any]:
    from air_inference.processing.metrics import (
        confidence_from_prediction,
        image_statistics,
    )
    from air_inference.processing.preview import save_preview
    from air_inference.processing.tiling import (
        predict_plane_tiled,
        required_tile_size,
    )
    from air_inference.tiff_metadata import (
        read_tiff_with_metadata,
        write_tiff_preserving,
    )
    from air_core.provenance import sha256_file
    from air_core.tiff_io import normalize_array, restore_array

    started = time.perf_counter()
    (
        mode,
        percentile_low,
        percentile_high,
        reinterpret,
        normalization_source,
    ) = _normalization_settings(configuration, record)
    source, metadata = read_tiff_with_metadata(input_path, reinterpret)
    if source.ndim not in (2, 3):
        raise ValueError(
            "Only 2-D and 3-D grayscale TIFFs are supported: "
            f"{source.shape}"
        )
    normalized, scale = normalize_array(
        source,
        mode,
        percentile_low,
        percentile_high,
    )
    planes = normalized if normalized.ndim == 3 else normalized[None, ...]
    tile_size = required_tile_size(
        int(configuration["inference"].get("tile_size", 512)),
        max(
            input_multiple,
            int(configuration["inference"].get("minimum_tile_multiple", 32)),
        ),
    )
    overlap = int(configuration["inference"].get("overlap", 96))
    if overlap >= tile_size:
        overlap = max(0, tile_size // 4)
    using_cuda = str(device).startswith("cuda")
    gpu_count = max(1, len(gpu_ids)) if using_cuda else 1
    total_batch = (
        max(1, int(batch_per_gpu)) * gpu_count
        if using_cuda
        else max(
            1,
            int(configuration["hardware"].get("cpu_batch_size", 1)),
        )
    )
    restored_planes: List[np.ndarray] = []
    mask_planes: List[np.ndarray] = []
    for plane in planes:
        restored, mask = predict_plane_tiled(
            torch,
            model,
            np.asarray(plane, dtype=np.float32),
            device,
            tile_size,
            overlap,
            total_batch,
            amp_enabled,
            str(configuration["inference"].get("blend_mode", "hann")),
            stop_event,
        )
        restored_planes.append(restored)
        mask_planes.append(mask)
    restored_normalized = np.stack(restored_planes, axis=0)
    mask_probability = np.stack(mask_planes, axis=0)
    if normalized.ndim == 2:
        restored_normalized = restored_normalized[0]
        mask_probability = mask_probability[0]
    restored_array = restore_array(restored_normalized, source, scale)
    confidence_parts = confidence_from_prediction(
        normalized,
        restored_normalized,
        mask_probability,
        float(
            configuration["inference"].get(
                "confidence_error_percentile",
                99.0,
            )
        ),
    )
    confidence = confidence_parts["confidence"]
    reference: Optional[np.ndarray] = None
    reference_path = _reference_path(input_path, input_root)
    if reference_path:
        try:
            reference = read_tiff_with_metadata(
                reference_path,
                reinterpret,
            )[0]
        except Exception:
            reference = None
    statistics = image_statistics(
        source,
        restored_array,
        normalized,
        restored_normalized,
        confidence,
        confidence_parts["uncertainty"],
        reference,
    )
    if not preview_only:
        write_tiff_preserving(
            output_paths["restored"],
            restored_array,
            metadata,
            bool(configuration["output"].get("preserve_tiff_resolution", True)),
        )
        if bool(configuration["application"].get("create_confidence_maps", True)):
            confidence_metadata = dict(metadata)
            confidence_metadata.pop("description", None)
            write_tiff_preserving(
                output_paths["confidence"],
                _confidence_output(confidence, configuration),
                confidence_metadata,
                bool(
                    configuration["output"].get(
                        "preserve_tiff_resolution",
                        True,
                    )
                ),
            )
    preview_enabled = preview_only or bool(
        configuration["application"].get("create_preview_png", True)
    )
    if preview_enabled:
        save_preview(
            source,
            restored_array,
            confidence,
            output_paths["preview"],
            os.path.basename(input_path),
            str(record.get("task", "unknown")),
            configuration,
        )
    duration = time.perf_counter() - started
    row: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "input_path": os.path.abspath(input_path),
        "relative_path": output_paths["relative_path"],
        "output_path": os.path.abspath(output_paths["restored"]),
        "confidence_path": (
            os.path.abspath(output_paths["confidence"])
            if bool(
                configuration["application"].get(
                    "create_confidence_maps",
                    True,
                )
            )
            else ""
        ),
        "preview_path": (
            os.path.abspath(output_paths["preview"])
            if preview_enabled
            else ""
        ),
        "task": str(record.get("task", "unknown")),
        "network": str(record.get("network_name", "unknown")),
        "network_display_name": str(
            record.get("network_display_name", record.get("network_name", ""))
        ),
        "checkpoint": str(record.get("checkpoint_path", "")),
        "epoch": int(record.get("epoch", 0)),
        "model_validation_loss": record.get("validation_loss", ""),
        "model_psnr": record.get("psnr", ""),
        "model_ssim": record.get("ssim", ""),
        "model_mae": record.get("mae", ""),
        "model_edge_error": record.get("edge_error", ""),
        "model_gradient_error": record.get("gradient_error", ""),
        "model_mask_dice": record.get("mask_dice", ""),
        "model_id": record.get("model_id", ""),
        "selection_profile": record.get("selection_profile", ""),
        "selection_score": record.get("selection_score", ""),
        "checkpoint_hash": record.get("file_hash", ""),
        "network_hash": record.get("checkpoint_network_hash", ""),
        "network_architecture_signature": record.get(
            "architecture_signature",
            "",
        ),
        "network_compatibility": record.get("compatibility_status", ""),
        "loss_hash": record.get("loss_hash", ""),
        "generator_name": record.get("generator_name", ""),
        "generator_hash": record.get("generator_hash", ""),
        "dataset_manifest_hash": record.get("dataset_manifest_hash", ""),
        "suite_version": record.get("suite_version", ""),
        "provenance_schema_version": record.get(
            "provenance_schema_version",
            "",
        ),
        "run_id": str(record.get("run_id", "")),
        "runtime_python": record.get("runtime_python", ""),
        "runtime_torch": record.get("runtime_torch", ""),
        "runtime_cuda": record.get("runtime_cuda", ""),
        "input_dtype": str(source.dtype),
        "input_shape": "x".join(str(value) for value in source.shape),
        "normalization": mode,
        "normalization_source": normalization_source,
        "normalization_low": scale["low"],
        "normalization_high": scale["high"],
        "tile_size": tile_size,
        "overlap": overlap,
        "batch_per_gpu": int(batch_per_gpu),
        "gpu_ids": (
            ",".join(str(value) for value in gpu_ids)
            if using_cuda
            else "cpu"
        ),
        "processing_seconds": duration,
        "input_hash": (
            sha256_file(input_path)
            if bool(configuration.get("provenance", {}).get(
                "hash_input_files",
                True,
            ))
            else ""
        ),
        "output_hash": (
            sha256_file(output_paths["restored"])
            if not preview_only
            and os.path.isfile(output_paths["restored"])
            and bool(configuration.get("provenance", {}).get(
                "hash_output_files",
                True,
            ))
            else ""
        ),
        "reference_path": reference_path or "",
        "status": "preview" if preview_only else "processed",
        **statistics,
    }
    return row


def inference_worker_entry(
    payload: Dict[str, Any],
    stop_event: Any,
    message_queue: Any,
) -> None:
    """Process one preview or a complete recursive file list in isolation."""
    gpu_ids = [int(value) for value in payload.get("gpu_ids", [])]
    _set_process_environment(gpu_ids)
    try:
        import torch

        from air_inference.files import output_paths_for_image

        configuration = payload["configuration"]
        record = dict(payload["model_record"])
        record["runtime_python"] = platform.python_version()
        record["runtime_torch"] = str(torch.__version__)
        record["runtime_cuda"] = str(getattr(torch.version, "cuda", ""))
        batch_per_gpu = max(1, int(payload.get("batch_per_gpu", 1)))
        model, device, amp_enabled, input_multiple = _load_model(
            torch,
            record,
            gpu_ids,
            configuration,
        )
<<<<<<< HEAD
        files = [str(value) for value in payload["files"]]
        input_root = str(payload["input_root"])
        output_root = str(payload["output_root"])
        preview_only = bool(payload.get("preview_only", False))
        total = len(files)
=======
        from air_inference.files import iter_tiffs

        is_preview = bool(payload.get("preview_only", False))
        if is_preview:
            files = (str(value) for value in payload.get("files", []))
        else:
            files = iter_tiffs(
                str(payload["input_root"]),
                recursive=bool(payload.get("recursive", True)),
                excluded_roots=[str(payload["output_root"])],
            )
        input_root = str(payload["input_root"])
        output_root = str(payload["output_root"])
        preview_only = bool(payload.get("preview_only", False))
        total = int(payload.get("file_count", 1))
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        started_at = datetime.now()
        processed = 0
        _safe_put(
            message_queue,
            "started",
            {
                "started_at": started_at.isoformat(timespec="seconds"),
                "total": total,
                "device": (
                    "CPU"
                    if not gpu_ids or not torch.cuda.is_available()
                    else (
                        "CUDA GPU " + str(gpu_ids[0])
                        if len(gpu_ids) == 1
                        else "CUDA GPUs "
                        + ",".join(str(value) for value in gpu_ids)
                        + " (DataParallel)"
                    )
                ),
                "visible_gpus": torch.cuda.device_count() if gpu_ids else 0,
                "physical_gpu_ids": list(gpu_ids),
            },
        )
        for index, input_path in enumerate(files, start=1):
            if stop_event.is_set():
                break
            paths = output_paths_for_image(
                input_path,
                input_root,
                output_root,
            )
            if (
                not preview_only
                and bool(configuration["application"].get("skip_existing", True))
                and os.path.isfile(paths["restored"])
            ):
                row = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "input_path": input_path,
                    "relative_path": paths["relative_path"],
                    "output_path": paths["restored"],
                    "status": "skipped_existing",
                    "task": record.get("task", "unknown"),
                    "network": record.get("network_name", "unknown"),
                    "checkpoint": record.get("checkpoint_path", ""),
                }
            else:
                row = _process_one(
                    torch,
                    model,
                    device,
                    amp_enabled,
                    input_path,
                    input_root,
                    paths,
                    record,
                    configuration,
                    batch_per_gpu,
                    gpu_ids,
                    input_multiple,
                    stop_event,
                    preview_only,
                )
            processed += 1
            elapsed = (datetime.now() - started_at).total_seconds()
            seconds_per_file = elapsed / max(1, processed)
            remaining = max(0, total - processed)
            estimated_end = datetime.now() + timedelta(
                seconds=seconds_per_file * remaining
            )
            _safe_put(message_queue, "result", row)
<<<<<<< HEAD
=======
            # All large image arrays stay local to _process_one() and are
            # released when it returns; only one image is in flight.
            row = None
            del row
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            _safe_put(
                message_queue,
                "progress",
                {
                    "processed": processed,
                    "total": total,
                    "current_file": input_path,
                    "elapsed_seconds": elapsed,
                    "estimated_end": estimated_end.isoformat(
                        timespec="seconds"
                    ),
                },
            )
        _safe_put(
            message_queue,
            "finished",
            {
                "reason": "stopped" if stop_event.is_set() else "complete",
                "processed": processed,
                "total": total,
            },
        )
    except BaseException as exc:
        _safe_put(
            message_queue,
            "failed",
            {
                "reason": failure_reason(exc),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
