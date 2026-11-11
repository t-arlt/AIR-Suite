"""Isolated CUDA batch-size probes.

Every probe runs in a fresh spawned process. A failed CUDA kernel therefore
cannot poison the controller or the real training process.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
from typing import Any, Dict, List, Sequence, Tuple

from air_trainer.config.manager import save_json_atomic
from air_trainer.core.plugin_registry import PluginRecord
from air_trainer.core.system_metrics import gpu_memory_signature


def _visible_gpu_environment(gpu_ids: Sequence[int]) -> None:
    """Restrict a child to selected physical GPUs before importing torch."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(item) for item in gpu_ids)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")


def batch_probe_process_entry(
    payload: Dict[str, Any],
    result_connection: Any,
) -> None:
    """Run one forward/backward probe and exit immediately on failure."""
    try:
        gpu_ids = [int(value) for value in payload["gpu_ids"]]
        _visible_gpu_environment(gpu_ids)
        import torch
        import torch.nn as nn

        from air_trainer.core.plugin_registry import import_plugin_module

        if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
            raise RuntimeError("No visible CUDA GPU in the probe process.")
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
        network_module = import_plugin_module(
            str(payload["network_path"]),
            "auto_batch_network",
        )
        loss_module = import_plugin_module(
            str(payload["loss_path"]),
            "auto_batch_loss",
        )
        if not callable(getattr(loss_module, "loss_per_sample", None)):
            raise ValueError(
                "The selected loss plug-in has no loss_per_sample()."
            )
        model = network_module.build_model(
            input_channels=1,
            output_channels=2,
            base_channels=int(payload["base_channels"]),
        ).to(device)
        local_ids = list(range(torch.cuda.device_count()))
        active_model: nn.Module = model
        if len(local_ids) > 1:
            active_model = nn.DataParallel(
                model,
                device_ids=local_ids,
                output_device=0,
            )
        active_model.train()
        use_amp = bool(payload["use_amp"])
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        total_batch = int(payload["batch_per_gpu"]) * len(local_ids)
        patch_size = int(payload["patch_size"])
        tensor = torch.zeros(
            total_batch,
            1,
            patch_size,
            patch_size,
            device=device,
            dtype=torch.float32,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        target = torch.rand_like(tensor)
        mask = torch.zeros_like(tensor)
        margin = max(1, patch_size // 4)
        mask[..., margin:-margin, margin:-margin] = 1.0
        metadata = [{} for _index in range(total_batch)]
        optimizer.zero_grad(set_to_none=True)
        try:
            context = torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp,
            )
        except AttributeError:
            context = torch.cuda.amp.autocast(
                dtype=torch.float16,
                enabled=use_amp,
            )
        from air_trainer.config.manager import deep_merge

        configuration = payload["configuration"]
        default_function = getattr(
            loss_module,
            "get_default_parameters",
            None,
        )
        default_loss_parameters = (
            default_function() if callable(default_function) else {}
        )
        configured_loss_parameters = (
            configuration.get("loss", {})
            .get("parameters", {})
            .get(str(payload["loss_name"]), {})
        )
        loss_parameters = deep_merge(
            default_loss_parameters,
            configured_loss_parameters
            if isinstance(configured_loss_parameters, dict)
            else {},
        )
        with context:
            output = active_model(tensor)
            loss = loss_module.loss_per_sample(
                str(payload["task"]),
                output,
                target,
                mask,
                metadata,
                configuration,
                loss_parameters,
            ).mean()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize(device)
        result_connection.send(
            {
                "success": True,
                "batch_per_gpu": int(payload["batch_per_gpu"]),
                "message": "",
            }
        )
        result_connection.close()
    except BaseException as exc:
        try:
            result_connection.send(
                {
                    "success": False,
                    "batch_per_gpu": int(payload.get("batch_per_gpu", 0)),
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
            result_connection.close()
        except Exception:
            pass
        raise SystemExit(2)


def _probe_candidate(
    network: PluginRecord,
    loss_record: PluginRecord,
    task: str,
    configuration: Dict[str, Any],
    gpu_ids: Sequence[int],
    batch_per_gpu: int,
) -> Tuple[bool, str]:
    """Run one CUDA probe through a one-way pipe without semaphores."""
    context = mp.get_context("spawn")
    result_reader, result_writer = context.Pipe(duplex=False)
    payload = {
        "network_path": network.path,
        "loss_path": loss_record.path,
        "loss_name": loss_record.name,
        "task": task,
        "configuration": configuration,
        "base_channels": int(configuration["training"]["base_channels"]),
        "patch_size": max(32, int(configuration["training"]["patch_size"])),
        "use_amp": bool(configuration["hardware"]["use_amp"]),
        "gpu_ids": list(gpu_ids),
        "batch_per_gpu": int(batch_per_gpu),
    }
    process = context.Process(
        target=batch_probe_process_entry,
        args=(payload, result_writer),
        name=(
            f"batch-probe-{network.name}-{loss_record.name}-"
            f"{batch_per_gpu}"
        ),
    )
    process.start()
    result_writer.close()
    timeout = max(
        10.0,
        float(
            configuration["hardware"]["auto_batch"][
                "probe_timeout_seconds"
            ]
        ),
    )
    process.join(timeout=timeout)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
        result_reader.close()
        try:
            process.close()
        except Exception:
            pass
        return False, "The isolated batch probe exceeded its time limit."

    result: Dict[str, Any] = {}
    try:
        while result_reader.poll():
            received = result_reader.recv()
            if isinstance(received, dict):
                result = received
    except (EOFError, OSError):
        pass
    finally:
        result_reader.close()

    exit_code = process.exitcode
    try:
        process.close()
    except Exception:
        pass
    success = bool(result.get("success")) and exit_code == 0
    message = str(result.get("message", ""))
    if not message and not success:
        message = f"The probe process exited with code {exit_code}."
    return success, message


def _cache_key(
    network: PluginRecord,
    loss_record: PluginRecord,
    task: str,
    configuration: Dict[str, Any],
    gpu_ids: Sequence[int],
) -> str:
    parameters = (
        configuration.get("loss", {})
        .get("parameters", {})
        .get(loss_record.name, {})
    )
    source = {
        "network": network.name,
        "network_hash": network.file_hash,
        "loss": loss_record.name,
        "loss_hash": loss_record.file_hash,
        "loss_parameters": parameters,
        "runtime_loss_scales": configuration.get("loss", {}).get(
            "runtime_scales",
            {},
        ),
        "task": task,
        "base_channels": int(configuration["training"]["base_channels"]),
        "patch_size": int(configuration["training"]["patch_size"]),
        "amp": bool(configuration["hardware"]["use_amp"]),
        "metrics": configuration.get("metrics", {}),
        "gpus": list(gpu_ids),
        "gpu_signature": gpu_memory_signature(gpu_ids),
    }
    encoded = json.dumps(source, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _load_cache(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def find_safe_batch_plan(
    network: PluginRecord,
    loss_record: PluginRecord,
    task: str,
    configuration: Dict[str, Any],
    gpu_ids: Sequence[int],
    cache_path: str,
    log: Any,
<<<<<<< HEAD
=======
    force_probe: bool = False,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
) -> Dict[str, Any]:
    """Calibrate one hardware/architecture combination once.

    The returned ``signature`` is reused by the conservative runtime batch
    controller. A new probe is required only after a hardware, architecture,
    loss, patch-size, network-width or AMP change.
    """
    configured = max(1, int(configuration["hardware"]["batch_per_gpu"]))
    settings = configuration["hardware"]["auto_batch"]
    key = _cache_key(
        network,
        loss_record,
        task,
        configuration,
        gpu_ids,
    )
<<<<<<< HEAD
    if not gpu_ids or not bool(settings["enabled"]):
=======
    if not gpu_ids or (
        not bool(settings["enabled"]) and not force_probe
    ):
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        return {
            "batch_per_gpu": configured,
            "probed_maximum": configured,
            "signature": key,
            "from_cache": False,
        }
    cache = _load_cache(cache_path)
<<<<<<< HEAD
    if bool(settings.get("reuse_cache", True)) and key in cache:
=======
    if (not force_probe and bool(settings.get("reuse_cache", True))
            and key in cache):
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        cached_entry = cache[key]
        selected = max(1, int(cached_entry["batch_per_gpu"]))
        safe = max(selected, int(cached_entry.get("probed_maximum", selected)))
        log(
            f"{network.display_name} / {loss_record.display_name}: "
            f"auto-batch calibration cache = {selected}/GPU "
            f"(safe maximum {safe}/GPU)."
        )
        return {
            "batch_per_gpu": selected,
            "probed_maximum": safe,
            "signature": key,
            "from_cache": True,
        }
    minimum = max(1, int(settings["minimum_per_gpu"]))
    maximum = max(minimum, int(settings["maximum_per_gpu"]))
    growth = max(2, int(settings.get("growth_factor", 2)))
    candidates: List[int] = []
    value = minimum
    while value < maximum:
        candidates.append(value)
        value *= growth
    candidates.append(maximum)
    safe = 0
    failed = maximum + 1
    for candidate in candidates:
        log(
            f"{network.display_name} / {loss_record.display_name}: "
            f"isolated auto-batch calibration {candidate}/GPU."
        )
        success, message = _probe_candidate(
            network,
            loss_record,
            task,
            configuration,
            gpu_ids,
            candidate,
        )
        if success:
            safe = candidate
            continue
        failed = candidate
        log(
            f"{network.display_name}: calibration {candidate}/GPU "
            f"failed: {message}"
        )
        break
    if safe > 0 and failed - safe > 1:
        low = safe + 1
        high = failed - 1
        while low <= high:
            candidate = (low + high) // 2
            success, message = _probe_candidate(
                network,
                loss_record,
                task,
                configuration,
                gpu_ids,
                candidate,
            )
            if success:
                safe = candidate
                low = candidate + 1
            else:
                high = candidate - 1
                log(
                    f"{network.display_name}: refinement calibration "
                    f"{candidate}/GPU failed: {message}"
                )
    if safe <= 0:
        safe = minimum
        log(
            f"{network.display_name}: no successful calibration. "
            f"Fallback to {safe}/GPU; OOM retry remains active."
        )
    safety_factor = float(settings.get("safety_factor", 0.80))
    selected = max(minimum, int(math.floor(safe * safety_factor)))
    selected = min(selected, safe)
    cache[key] = {
        "batch_per_gpu": selected,
        "probed_maximum": safe,
        "network": network.name,
        "loss": loss_record.name,
        "gpu_ids": list(gpu_ids),
        "signature": key,
    }
    save_json_atomic(cache_path, cache)
    log(
        f"{network.display_name}: calibrated batch {selected}/GPU "
        f"(safe maximum {safe}/GPU)."
    )
    return {
        "batch_per_gpu": selected,
        "probed_maximum": safe,
        "signature": key,
        "from_cache": False,
    }


def find_safe_batch_size(
    network: PluginRecord,
    loss_record: PluginRecord,
    task: str,
    configuration: Dict[str, Any],
    gpu_ids: Sequence[int],
    cache_path: str,
    log: Any,
) -> int:
    """Backward-compatible wrapper returning the calibrated batch size."""
    plan = find_safe_batch_plan(
        network,
        loss_record,
        task,
        configuration,
        gpu_ids,
        cache_path,
        log,
    )
    return int(plan["batch_per_gpu"])
