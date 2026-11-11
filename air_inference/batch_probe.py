"""Disposable-process auto-batch probing for inference."""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from typing import Any, Dict, List, Sequence, Tuple

from air_core.system_metrics import gpu_memory_signature


def _set_visible_devices(gpu_ids: Sequence[int]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(item) for item in gpu_ids)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _probe_worker(
    model_record: Dict[str, Any],
    gpu_ids: List[int],
    per_gpu: int,
    tile_size: int,
    amp_enabled: bool,
    connection: Any,
) -> None:
    """Run one forward-only batch probe and then exit completely."""
    _set_visible_devices(gpu_ids)
    try:
        import torch

        from air_core.plugin_registry import import_plugin_module
        from air_core.model_state import strip_module_prefix

        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            raise RuntimeError("CUDA is unavailable in the probe process.")
        module = import_plugin_module(
            str(model_record["network_path"]),
            "inference_probe_network",
        )
        model = module.build_model(
            input_channels=1,
            output_channels=2,
            base_channels=int(model_record["base_channels"]),
        )
        try:
            checkpoint = torch.load(
                str(model_record["checkpoint_path"]),
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(
                str(model_record["checkpoint_path"]),
                map_location="cpu",
            )
        model.load_state_dict(
            strip_module_prefix(checkpoint["model_state"]),
            strict=True,
        )
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
        model = model.to(device)
        active_model: Any = model
        visible_count = torch.cuda.device_count()
        if visible_count > 1:
            active_model = torch.nn.DataParallel(
                model,
                device_ids=list(range(visible_count)),
                output_device=0,
            )
        active_model.eval()
        total_batch = max(1, int(per_gpu)) * visible_count
        tensor = torch.zeros(
            total_batch,
            1,
            tile_size,
            tile_size,
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            try:
                context = torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=amp_enabled,
                )
            except (AttributeError, TypeError):
                context = torch.cuda.amp.autocast(
                    dtype=torch.float16,
                    enabled=amp_enabled,
                )
            with context:
                output = active_model(tensor)
                _ = torch.sigmoid(output).mean()
        torch.cuda.synchronize(device)
        peak = float(torch.cuda.max_memory_allocated(device))
        connection.send({"ok": True, "peak_bytes": peak})
    except BaseException as exc:
        connection.send(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
    finally:
        connection.close()


def _cache_path() -> str:
    root = os.path.join(os.path.expanduser("~"), ".air_suite", "cache")
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, "inference_auto_batch.json")


def _load_cache() -> Dict[str, Any]:
    path = _cache_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _save_cache(value: Dict[str, Any]) -> None:
    path = _cache_path()
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
    os.replace(temporary, path)


def _cache_key(
    model_record: Dict[str, Any],
    gpu_ids: Sequence[int],
    tile_size: int,
    amp_enabled: bool,
) -> str:
    raw = "|".join(
        [
            str(model_record.get("file_hash", "")),
            str(model_record.get("architecture_signature", "")),
            gpu_memory_signature(gpu_ids),
            str(tile_size),
            str(bool(amp_enabled)),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _run_candidate(
    model_record: Dict[str, Any],
    gpu_ids: List[int],
    per_gpu: int,
    tile_size: int,
    amp_enabled: bool,
    timeout_seconds: float,
) -> Tuple[bool, Dict[str, Any]]:
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_probe_worker,
        args=(
            model_record,
            gpu_ids,
            per_gpu,
            tile_size,
            amp_enabled,
            child,
        ),
        name=f"air-inference-batch-probe-{per_gpu}",
    )
    process.start()
    child.close()
    payload: Dict[str, Any]
    try:
        if not parent.poll(timeout_seconds):
            process.terminate()
            process.join(timeout=5.0)
            return False, {"error": "Batch probe timed out."}
        payload = parent.recv()
    finally:
        parent.close()
    process.join(timeout=10.0)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
    return bool(payload.get("ok")), payload


def determine_batch_per_gpu(
    model_record: Dict[str, Any],
    gpu_ids: Sequence[int],
    tile_size: int,
    configuration: Dict[str, Any],
    log: Any = print,
) -> int:
    """Find a safe inference tile batch using disposable CUDA processes."""
    hardware = configuration["hardware"]
    auto_batch = hardware["auto_batch"]
    fallback = max(1, int(hardware.get("batch_per_gpu", 1)))
    selected_gpus = [int(value) for value in gpu_ids]
<<<<<<< HEAD
    if not selected_gpus or not bool(auto_batch.get("enabled", True)):
=======
    if not selected_gpus:
        log("CPU inference: using configured CPU batch size.")
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        return fallback
    cache_key = _cache_key(
        model_record,
        selected_gpus,
        tile_size,
        bool(hardware.get("use_amp", True)),
    )
<<<<<<< HEAD
=======
    if not bool(auto_batch.get("enabled", True)):
        cached = _load_cache().get(cache_key)
        selected = (cached if isinstance(cached, int)
                    and cached > 0 else fallback)
        log(
            "Inference auto-batch OFF: retained "
            f"{selected}/GPU (no calibration)."
        )
        return selected
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    if bool(auto_batch.get("reuse_cache", True)):
        cached = _load_cache().get(cache_key)
        if isinstance(cached, int) and cached > 0:
            log(f"Reusing cached inference batch: {cached} per GPU.")
            return cached
    minimum = max(1, int(auto_batch.get("minimum_per_gpu", 1)))
    maximum = max(minimum, int(auto_batch.get("maximum_per_gpu", 32)))
    growth = max(2, int(auto_batch.get("growth_factor", 2)))
    timeout = max(10.0, float(auto_batch.get("probe_timeout_seconds", 120)))
    amp_enabled = bool(hardware.get("use_amp", True))
    candidates: List[int] = []
    value = minimum
    while value <= maximum:
        candidates.append(value)
        if value == maximum:
            break
        value = min(maximum, value * growth)
        if candidates and value == candidates[-1]:
            break
    safe = 0
    peak = 0.0
    for candidate in candidates:
        log(f"Probing inference batch {candidate} per GPU.")
        success, payload = _run_candidate(
            model_record,
            selected_gpus,
            candidate,
            tile_size,
            amp_enabled,
            timeout,
        )
        if not success:
            log(
                f"Batch {candidate}/GPU rejected: "
                f"{payload.get('error', 'unknown failure')}"
            )
            break
        safe = candidate
        peak = float(payload.get("peak_bytes", 0.0))
    if safe <= 0:
        conservative = 1
        log(
            "Auto-batch found no successful CUDA candidate; "
            "using 1 tile per GPU."
        )
        return conservative
    safety = float(auto_batch.get("safety_factor", 0.80))
    selected = max(minimum, int(math.floor(safe * safety)))
    selected = min(safe, selected)
    log(
        f"Auto-batch safe to {safe}/GPU; using {selected}/GPU. "
        f"Probe peak: {peak / (1024**2):.1f} MiB."
    )
    cache = _load_cache()
    cache[cache_key] = selected
    _save_cache(cache)
    return selected
