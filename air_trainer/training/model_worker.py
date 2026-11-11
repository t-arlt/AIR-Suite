"""Isolated per-candidate training process for AIR Trainer.

PyTorch is imported only after ``CUDA_VISIBLE_DEVICES`` has been set. Each
CNN/loss candidate runs in a fresh child process so OOM and launch failures
cannot poison later training. AIR Suite v1.3.1 adds equal-sample budgets,
conservative VRAM-driven batch adaptation and detailed epoch telemetry.
"""

from __future__ import annotations

import json
import os
import random
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from air_core.training_budget import candidate_id, candidate_label
from air_trainer.core.messages import process_log, safe_queue_put
from air_trainer.core.plugin_registry import PluginRecord


def _set_visible_devices(gpu_ids: Sequence[int]) -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(item) for item in gpu_ids)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")


def _failure_reason(error: BaseException) -> str:
    text = str(error).lower()
    if "out of memory" in text:
        return "oom"
    cuda_tokens = (
        "cuda error",
        "cublas",
        "cudnn",
        "device-side assert",
        "launch failure",
        "unspecified launch failure",
        "illegal memory access",
    )
    if any(token in text for token in cuda_tokens):
        return "cuda_error"
    return "error"


def _create_grad_scaler(torch: Any, enabled: bool) -> Any:
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast_context(torch: Any, enabled: bool) -> Any:
    try:
        return torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=enabled,
        )
    except AttributeError:
        return torch.cuda.amp.autocast(
            dtype=torch.float16,
            enabled=enabled,
        )


def _seed_everything(torch: Any, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        try:
            torch.cuda.manual_seed_all(seed)
        except Exception:
            pass


def _configure_torch(torch: Any, configuration: Dict[str, Any]) -> None:
    if not torch.cuda.is_available():
        return
    allow_tf32 = bool(configuration["hardware"]["allow_tf32"])
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    except Exception:
        pass


def _optimizer_to_device(
    torch: Any,
    optimizer: Any,
    device: Any,
) -> None:
    for optimizer_state in optimizer.state.values():
        for key, value in optimizer_state.items():
            if torch.is_tensor(value):
                optimizer_state[key] = value.to(device)


def _required_multiple(module: Any) -> int:
    requirements = getattr(module, "get_model_requirements", None)
    if callable(requirements):
        value = requirements()
        if isinstance(value, dict):
            return max(1, int(value.get("input_multiple", 32)))
    info = getattr(module, "PLUGIN_INFO", {})
    if isinstance(info, dict):
        return max(1, int(info.get("input_multiple", 32)))
    return 32


<<<<<<< HEAD
def _new_state() -> Dict[str, Any]:
    return {
        "epoch": 0,
        "samples_seen": 0,
        "optimizer_steps": 0,
        "training_time_seconds": 0.0,
        "best_validation": float("inf"),
        "last_validation": float("inf"),
        "batch_control_state": {},
        "history": {
            "train": [],
            "validation": [],
            "psnr": [],
            "ssim": [],
            "mae": [],
            "edge_error": [],
            "gradient_error": [],
            "mask_dice": [],
            "samples_seen": [],
            "optimizer_steps": [],
            "batch_per_gpu": [],
            "samples_per_second": [],
            "gpu_utilization": [],
            "vram_peak": [],
        },
    }

=======
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)

def _load_json_dict(path: str) -> Dict[str, Any]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _load_checkpoint(
    torch: Any,
    paths: Dict[str, str],
    task: str,
    network: PluginRecord,
    loss_record: PluginRecord,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    message_queue: Any,
) -> Dict[str, Any]:
    """Load the candidate checkpoint or a compatible legacy network model."""
    from air_trainer.training.checkpoints import strip_module_prefix

<<<<<<< HEAD
    state = _new_state()
=======
    from air_trainer.training.checkpoints import new_training_state

    state = new_training_state()
    state.pop("loaded_at", None)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    path = paths["latest"]
    legacy = False
    if not os.path.isfile(path):
        legacy_path = str(paths.get("legacy_latest", ""))
        if legacy_path and os.path.isfile(legacy_path):
            path = legacy_path
            legacy = True
        else:
            return state
    try:
        try:
            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")
        if checkpoint.get("task") not in (None, task):
            raise ValueError("The checkpoint belongs to another task.")
        if checkpoint.get("network_name") not in (None, network.name):
            raise ValueError("The checkpoint belongs to another network.")
        model.load_state_dict(
            strip_module_prefix(checkpoint["model_state"]),
            strict=True,
        )
        checkpoint_loss = checkpoint.get("loss_name")
        loss_changed = checkpoint_loss not in (None, loss_record.name)
        if legacy or loss_changed:
            process_log(
                message_queue,
                "Compatible model weights were loaded; optimizer, scheduler "
                "and AMP scaler start fresh for this CNN/loss candidate.",
            )
        else:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
            except Exception:
                process_log(message_queue, "Optimizer was reinitialized.")
            try:
                scheduler.load_state_dict(checkpoint["scheduler_state"])
            except Exception:
                process_log(message_queue, "Scheduler was reinitialized.")
            try:
                scaler.load_state_dict(checkpoint.get("scaler_state", {}))
            except Exception:
                process_log(message_queue, "AMP scaler was reinitialized.")
        if not legacy and not loss_changed:
            state["epoch"] = int(checkpoint.get("epoch", 0))
            state["samples_seen"] = int(checkpoint.get("samples_seen", 0))
            state["optimizer_steps"] = int(
                checkpoint.get("optimizer_steps", 0)
            )
            state["training_time_seconds"] = float(
                checkpoint.get("training_time_seconds", 0.0)
            )
            state["best_validation"] = float(
                checkpoint.get("best_validation", float("inf"))
            )
            state["last_validation"] = float(
                checkpoint.get("last_validation", float("inf"))
            )
            state["batch_control_state"] = dict(
                checkpoint.get("batch_control_state", {})
            )
            loaded_history = checkpoint.get("history", {})
            for key in state["history"]:
                state["history"][key] = list(loaded_history.get(key, []))
            process_log(
                message_queue,
                f"Checkpoint loaded at epoch {state['epoch']}; "
                f"{state['samples_seen']} samples seen.",
            )
        else:
            process_log(
                message_queue,
                "Architecture-compatible weights were used as initialization; "
                "candidate counters and metric histories start at zero.",
            )
    except Exception as exc:
        process_log(
            message_queue,
            f"Checkpoint ignored: {type(exc).__name__}: {exc}",
        )
    return state


def _checkpoint_payload(
    network: PluginRecord,
    loss_record: PluginRecord,
    task: str,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    state: Dict[str, Any],
    configuration: Dict[str, Any],
    batch_per_gpu: int,
    hyperparameters: Dict[str, float],
    round_context: Dict[str, Any],
    dataset_count: int,
    dataset_hash: str,
    torch_module: Any,
    candidate_name: str,
) -> Dict[str, Any]:
    """Build a complete, restartable checkpoint payload."""
    from air_core.normalization import NormalizationPolicy
    from air_core.provenance import build_checkpoint_provenance
    from air_core.tasks import get_task_spec
    from air_core.version import PROVENANCE_SCHEMA_VERSION
    from air_trainer.version import APP_VERSION

    model_state = model.state_dict()
    normalization_policy = NormalizationPolicy.from_trainer_configuration(
        configuration,
        use_real_preview=False,
    ).to_dict()
    provenance = build_checkpoint_provenance(
        task=task,
        network=network,
        loss=loss_record,
        model_state=model_state,
        configuration=configuration,
        batch_per_gpu=batch_per_gpu,
        round_context=round_context,
        dataset_count=dataset_count,
        dataset_hash=dataset_hash,
        torch_module=torch_module,
    )
    return {
        "application_version": APP_VERSION,
        "checkpoint_schema_version": PROVENANCE_SCHEMA_VERSION,
        "candidate_id": candidate_name,
        "task": task,
        "task_spec": get_task_spec(task).to_dict(),
        "network_name": network.name,
        "network_file": os.path.basename(network.path),
        "network_version": network.version,
        "network_hash": network.file_hash,
        "loss_name": loss_record.name,
        "loss_file": os.path.basename(loss_record.path),
        "loss_version": loss_record.version,
        "loss_hash": loss_record.file_hash,
        "model_state": model_state,
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": state["epoch"],
        "samples_seen": state["samples_seen"],
        "optimizer_steps": state["optimizer_steps"],
        "training_time_seconds": state["training_time_seconds"],
        "best_validation": state["best_validation"],
        "last_validation": state["last_validation"],
        "batch_control_state": state["batch_control_state"],
        "history": state["history"],
        "batch_per_gpu": batch_per_gpu,
        "base_channels": int(configuration["training"]["base_channels"]),
        "patch_size": int(configuration["training"]["patch_size"]),
        "hyperparameters": hyperparameters,
        "round_context": round_context,
        "normalization_policy": normalization_policy,
        "provenance": provenance,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }


def _save_checkpoint(
    torch_module: Any,
    checkpoint: Dict[str, Any],
    path: str,
) -> None:
    from air_core.provenance import write_manifest
    from air_trainer.training.checkpoints import atomic_torch_save

    atomic_torch_save(torch_module, checkpoint, path)
    write_manifest(path, checkpoint)


def _apply_optimizer_hyperparameters(
    optimizer: Any,
    hyperparameters: Dict[str, float],
) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(hyperparameters["learning_rate"])
        group["weight_decay"] = float(hyperparameters["weight_decay"])


def _phase_started(torch: Any, device: Any, synchronize: bool) -> float:
    if synchronize and device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _phase_elapsed(
    torch: Any,
    device: Any,
    started: float,
    synchronize: bool,
) -> float:
    if synchronize and device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - started


def _train_epoch(
    torch: Any,
    active_model: Any,
    raw_model: Any,
    optimizer: Any,
    scaler: Any,
    loader: Any,
    task: str,
    loss_module: Any,
    loss_parameters: Dict[str, Any],
    device: Any,
    amp_enabled: bool,
    configuration: Dict[str, Any],
    stop_event: Any,
) -> Tuple[float, Dict[str, float], int, int]:
    """Train one fair-budget epoch and return detailed timing telemetry."""
    from air_core.performance import (
        finalize_timing_profile,
        loader_queue_depth,
        mean_or_nan,
    )

    active_model.train()
    accumulated = 0.0
    batch_count = 0
    sample_count = 0
    optimizer_steps = 0
    timings = {
        "data_loading_time": 0.0,
        "cpu_transform_time": 0.0,
        "h2d_transfer_time": 0.0,
        "forward_time": 0.0,
        "backward_time": 0.0,
        "optimizer_time": 0.0,
    }
    queue_depths: List[float] = []
    sample_every = max(
        1,
        int(
            configuration.get("performance", {}).get(
                "cuda_timing_sample_every_batches",
                10,
            )
        ),
    )
    sampled_phase_values: Dict[str, List[float]] = {
        "h2d_transfer_time": [],
        "forward_time": [],
        "backward_time": [],
        "optimizer_time": [],
    }
    iterator = iter(loader)
    epoch_started = time.perf_counter()
    data_started = epoch_started
    while True:
        try:
            batch = next(iterator)
        except StopIteration:
            break
        timings["data_loading_time"] += time.perf_counter() - data_started
        if stop_event.is_set():
            break
        try:
            timings["cpu_transform_time"] += float(
                batch.get("cpu_transform_seconds", 0.0)
            )
        except (TypeError, ValueError):
            pass
        queue_depth = loader_queue_depth(iterator)
        if queue_depth is not None:
            queue_depths.append(queue_depth)
        synchronize = device.type == "cpu" or batch_count % sample_every == 0

        started = _phase_started(torch, device, synchronize)
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        elapsed = _phase_elapsed(torch, device, started, synchronize)
        if synchronize:
            sampled_phase_values["h2d_transfer_time"].append(elapsed)

        optimizer.zero_grad(set_to_none=True)
        started = _phase_started(torch, device, synchronize)
        with _autocast_context(torch, amp_enabled):
            prediction = active_model(images)
            losses = loss_module.loss_per_sample(
                task,
                prediction,
                targets,
                masks,
                batch["metadata"],
                configuration,
                loss_parameters,
            )
            loss = losses.mean()
        elapsed = _phase_elapsed(torch, device, started, synchronize)
        if synchronize:
            sampled_phase_values["forward_time"].append(elapsed)
        if not torch.isfinite(loss):
            data_started = time.perf_counter()
            continue

        started = _phase_started(torch, device, synchronize)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(),
            float(configuration["hardware"]["gradient_clip"]),
        )
        elapsed = _phase_elapsed(torch, device, started, synchronize)
        if synchronize:
            sampled_phase_values["backward_time"].append(elapsed)

        started = _phase_started(torch, device, synchronize)
        scaler.step(optimizer)
        scaler.update()
        elapsed = _phase_elapsed(torch, device, started, synchronize)
        if synchronize:
            sampled_phase_values["optimizer_time"].append(elapsed)

        current_samples = int(images.shape[0])
        accumulated += float(loss.detach().cpu()) * current_samples
        sample_count += current_samples
        batch_count += 1
        optimizer_steps += 1
        data_started = time.perf_counter()

    train_time = time.perf_counter() - epoch_started
    for key, values in sampled_phase_values.items():
        if values and batch_count > 0:
            timings[key] = mean_or_nan(values) * batch_count
    profile = finalize_timing_profile(timings, train_time)
    profile["data_loader_queue_depth_mean"] = mean_or_nan(queue_depths)
    profile["data_loader_queue_depth_peak"] = (
        max(queue_depths) if queue_depths else float("nan")
    )
    profile["batches"] = float(batch_count)
    profile["samples"] = float(sample_count)
    profile["samples_per_second"] = (
        float(sample_count) / train_time if train_time > 0.0 else float("nan")
    )
    return (
        accumulated / max(1, sample_count),
        profile,
        sample_count,
        optimizer_steps,
    )


def _validate(
    torch: Any,
    active_model: Any,
    loader: Any,
    task: str,
    loss_module: Any,
    loss_parameters: Dict[str, Any],
    device: Any,
    amp_enabled: bool,
    configuration: Dict[str, Any],
    stop_event: Any,
) -> Tuple[
    float,
    Dict[str, float],
    Dict[str, np.ndarray],
    List[Dict[str, Any]],
    float,
]:
    """Validate one epoch and return the total validation wall time."""
    from air_trainer.training.objectives import quality_metrics

    validation_started = time.perf_counter()
    active_model.eval()
    loss_sum = 0.0
    sample_count = 0
    metric_sums = {
        "psnr": 0.0,
        "ssim": 0.0,
        "mae": 0.0,
        "edge_error": 0.0,
        "gradient_error": 0.0,
        "mask_dice": 0.0,
    }
    preview: Dict[str, np.ndarray] = {}
    hard_samples: List[Dict[str, Any]] = []
    report_count = max(
        1,
        int(
            configuration.get("adaptive", {})
            .get("replay", {})
            .get("hard_sample_report_count", 32)
        ),
    )
    with torch.no_grad():
        for batch in loader:
            if stop_event.is_set():
                break
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with _autocast_context(torch, amp_enabled):
                prediction = active_model(images)
                losses = loss_module.loss_per_sample(
                    task,
                    prediction,
                    targets,
                    masks,
                    batch["metadata"],
                    configuration,
                    loss_parameters,
                )
            metrics = quality_metrics(
                prediction.float(),
                targets,
                masks,
                configuration,
            )
            current_batch = int(images.shape[0])
            loss_values = losses.detach().float().cpu().numpy()
            loss_sum += float(np.sum(loss_values))
            sample_count += current_batch
            for key, values in metrics.items():
                metric_sums[key] += float(values.detach().sum().cpu())
            for identifier, metadata, loss_value in zip(
                batch["id"],
                batch["metadata"],
                loss_values,
            ):
                hard_samples.append(
                    {
                        "id": str(identifier),
                        "loss": float(loss_value),
                        "metadata": (
                            metadata if isinstance(metadata, dict) else {}
                        ),
                    }
                )
            hard_samples.sort(
                key=lambda item: float(item["loss"]),
                reverse=True,
            )
            del hard_samples[report_count:]
            if not preview:
                preview = {
                    "identifier": str(batch["id"][0]),
                    "image": images[0, 0].detach().float().cpu().numpy(),
                    "target": targets[0, 0].detach().float().cpu().numpy(),
                    "restored": torch.sigmoid(
                        prediction[0, 1]
                    ).detach().float().cpu().numpy(),
                    "mask": torch.sigmoid(
                        prediction[0, 0]
                    ).detach().float().cpu().numpy(),
                }
    divisor = max(1, sample_count)
    aggregate = {key: value / divisor for key, value in metric_sums.items()}
    return (
        loss_sum / divisor,
        aggregate,
        preview,
        hard_samples,
        time.perf_counter() - validation_started,
    )


def _reset_peak_memory(torch: Any, local_ids: Sequence[int]) -> None:
    for index in local_ids:
        try:
            torch.cuda.reset_peak_memory_stats(index)
        except Exception:
            pass


def _peak_vram(
    torch: Any,
    local_ids: Sequence[int],
) -> Tuple[float, Dict[str, float]]:
    values: Dict[str, float] = {}
    for index in local_ids:
        try:
            allocated = float(torch.cuda.max_memory_allocated(index))
            total = float(torch.cuda.get_device_properties(index).total_memory)
        except Exception:
            continue
        if total > 0.0:
            values[str(index)] = 100.0 * allocated / total
    peak = max(values.values()) if values else float("nan")
    return peak, values


def _shutdown_loader(loader: Any) -> None:
    """Stop persistent workers before rebuilding a loader at a new batch."""
    iterator = getattr(loader, "_iterator", None)
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:
            pass


def _performance_record(
    train_profile: Dict[str, Any],
    resource_profile: Dict[str, Any],
    validation_time: float,
    peak_vram: float,
) -> Dict[str, Any]:
    result = dict(train_profile)
    result.update(resource_profile)
    result["validation_time"] = float(validation_time)
    result["vram_allocated_peak_percent"] = float(peak_vram)
    sampled_peak = result.get("vram_used_peak_percent", float("nan"))
    try:
        sampled_peak = float(sampled_peak)
    except (TypeError, ValueError):
        sampled_peak = float("nan")
    if np.isfinite(sampled_peak) and np.isfinite(peak_vram):
        result["effective_vram_peak_percent"] = max(sampled_peak, peak_vram)
    elif np.isfinite(sampled_peak):
        result["effective_vram_peak_percent"] = sampled_peak
    else:
        result["effective_vram_peak_percent"] = peak_vram
    return result


def _copy_dict(values: Dict[str, Any]) -> Dict[str, Any]:
    return {str(key): value for key, value in values.items()}


def model_training_process_entry(
    payload: Dict[str, Any],
    stop_event: Any,
    message_queue: Any,
) -> None:
    """Train one selected CNN/loss candidate in a fresh process."""
    network = PluginRecord.from_dict(payload["network"])
    loss_record = PluginRecord.from_dict(payload["loss"])
    candidate_name = str(
        payload.get("candidate_id")
        or candidate_id(network.name, loss_record.name)
    )
    display_name = candidate_label(
        network.display_name,
        loss_record.display_name,
    )
    gpu_ids = [int(value) for value in payload.get("gpu_ids", [])]
    _set_visible_devices(gpu_ids)
    reason = "success"
    current_batch_for_exit = max(1, int(payload.get("batch_per_gpu", 1)))
    try:
        process_log(
            message_queue,
            f"{display_name}: training process started; importing PyTorch.",
        )
        import torch
        import torch.nn as nn

        from air_core.batch_control import observe_vram_and_adjust
        from air_core.performance import ResourceSampler
        from air_core.provenance import dataset_manifest_hash
        from air_trainer.config.manager import deep_merge
        from air_trainer.core.dataset_index import (
            scan_training_records,
            scan_training_sources,
        )
        from air_trainer.core.plugin_registry import import_plugin_module
        from air_trainer.training.checkpoints import (
            append_jsonl,
            checkpoint_paths,
        )
        from air_trainer.training.csv_history import append_training_overview
        from air_trainer.training.loaders import build_data_loaders
        from air_trainer.training.preview import (
            confidence_from_probability,
            next_preview_path,
            save_restoration_preview,
        )
        from air_trainer.training.real_preview import (
            load_real_preview_plane,
            predict_real_plane_tiled,
        )

        configuration = payload["configuration"]
        task = str(payload["task"])
        output_paths = payload["output_paths"]
        dataset_paths = payload.get("dataset_paths", {})
        dataset_sources = payload.get("dataset_sources", [])
        real_data_root = str(payload.get("real_data_root", "")).strip()
        epochs = max(1, int(payload["epochs"]))
        batch_per_gpu = max(1, int(payload["batch_per_gpu"]))
        current_batch_for_exit = batch_per_gpu
        hyperparameters = {
            key: float(value)
            for key, value in payload.get("hyperparameters", {}).items()
        }
        round_context = dict(payload.get("round_context", {}))
        current_round = int(round_context.get("round", 0))
        samples_per_epoch = max(
            1,
            int(round_context.get("samples_per_epoch", 1)),
        )
        samples_per_candidate = max(
            samples_per_epoch * epochs,
            int(round_context.get("samples_per_candidate", 0)),
        )
        samples_seen_before = max(
            0,
            int(round_context.get("samples_seen_before", 0)),
        )
        target_samples_seen = max(
            samples_seen_before + samples_per_candidate,
            int(round_context.get("target_samples_seen", 0)),
        )
        _seed_everything(
            torch,
            int(configuration["application"]["seed"])
            + int(network.file_hash[:8], 16)
            + int(loss_record.file_hash[:8], 16)
            + current_round,
        )
        _configure_torch(torch, configuration)
        module = import_plugin_module(network.path, "network_training")
        loss_module = import_plugin_module(
            loss_record.path,
            "loss_training",
        )
        if not callable(getattr(loss_module, "loss_per_sample", None)):
            raise ValueError(
                "The selected loss plug-in has no loss_per_sample() function."
            )
        default_function = getattr(
            loss_module,
            "get_default_parameters",
            None,
        )
        default_loss_parameters = (
            default_function() if callable(default_function) else {}
        )
        configured_loss_parameters = (
            configuration.setdefault("loss", {})
            .setdefault("parameters", {})
            .get(loss_record.name, {})
        )
        loss_parameters = deep_merge(
            default_loss_parameters,
            configured_loss_parameters
            if isinstance(configured_loss_parameters, dict)
            else {},
        )
        model = module.build_model(
            input_channels=1,
            output_channels=2,
            base_channels=int(configuration["training"]["base_channels"]),
        ).cpu()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(configuration["training"]["learning_rate"]),
            weight_decay=float(configuration["training"]["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(configuration["training"]["scheduler_factor"]),
            patience=int(configuration["training"]["scheduler_patience"]),
        )
        mode = str(configuration["hardware"]["device_mode"]).lower()
        cuda_count = (
            torch.cuda.device_count() if torch.cuda.is_available() else 0
        )
        if mode == "cpu" or cuda_count <= 0:
            device = torch.device("cpu")
            local_ids: List[int] = []
            amp_enabled = False
            process_log(message_queue, f"{display_name}: CPU training.")
        else:
            torch.cuda.set_device(0)
            device = torch.device("cuda:0")
            local_ids = list(range(cuda_count))
            amp_enabled = bool(configuration["hardware"]["use_amp"])
            process_log(
                message_queue,
                f"{display_name}: CUDA on physical GPUs {gpu_ids}; "
                f"local IDs {local_ids}.",
            )
        scaler = _create_grad_scaler(torch, amp_enabled)
        paths = checkpoint_paths(
            output_paths,
            candidate_name,
            legacy_network_name=network.name,
        )
        state = _load_checkpoint(
            torch,
            paths,
            task,
            network,
            loss_record,
            model,
            optimizer,
            scheduler,
            scaler,
            message_queue,
        )
        incoming_batch_state = payload.get("batch_control_state", {})
        if isinstance(incoming_batch_state, dict) and incoming_batch_state:
            state["batch_control_state"] = dict(incoming_batch_state)
        if not hyperparameters:
            hyperparameters = {
                "learning_rate": float(
                    configuration["training"]["learning_rate"]
                ),
                "weight_decay": float(
                    configuration["training"]["weight_decay"]
                ),
                "mask_loss_scale": 1.0,
                "image_loss_scale": 1.0,
                "detail_loss_scale": 1.0,
                "augmentation_strength": float(
                    configuration["training"].get(
                        "augmentation_strength",
                        1.0,
                    )
                ),
            }
        _apply_optimizer_hyperparameters(optimizer, hyperparameters)
        if isinstance(dataset_sources, list) and dataset_sources:
            records = scan_training_sources(dataset_sources)
        else:
            records = scan_training_records(dataset_paths)
        minimum = int(configuration["application"]["minimum_training_images"])
        if len(records) < minimum:
            raise RuntimeError(
                f"Only {len(records)} complete IMAGE/GT pairs were found; "
                f"the minimum is {minimum}."
            )
        dataset_hash = dataset_manifest_hash(records)
        model.to(device)
        _optimizer_to_device(torch, optimizer, device)
        gpu_count = max(1, len(local_ids))
        difficulty_manifest = _load_json_dict(
            str(payload.get("difficulty_manifest_path", ""))
        )
        active_model: nn.Module = model
        if len(local_ids) > 1:
            active_model = nn.DataParallel(
                model,
                device_ids=local_ids,
                output_device=0,
            )
        producer_depth = payload.get("producer_queue_depth")
        performance_settings = configuration.get("performance", {})
        resource_interval = float(
            performance_settings.get(
                "resource_sample_interval_seconds",
                0.75,
            )
        )

        def rebuild_loaders(current_batch: int) -> Tuple[Any, Any, int]:
            total = current_batch * gpu_count
            loaders = build_data_loaders(
                records,
                configuration,
                total,
                device.type == "cuda",
                _required_multiple(module),
                difficulty_manifest=difficulty_manifest,
                current_round=current_round,
                samples_per_epoch=samples_per_epoch,
            )
            return loaders[0], loaders[1], total

        training_loader, validation_loader, total_batch = rebuild_loaders(
            batch_per_gpu
        )
        process_log(
            message_queue,
            f"{display_name}: {len(records)} images; fair budget "
            f"{samples_per_candidate} samples ({samples_per_epoch}/epoch), "
            f"cumulative target {target_samples_seen}; "
            f"patch {configuration['training']['patch_size']}; "
            f"base channels {configuration['training']['base_channels']}; "
            f"batch {batch_per_gpu}/GPU ({total_batch} total).",
        )
        last_metrics: Dict[str, float] = {}
        last_hard_samples: List[Dict[str, Any]] = []
        last_peak = float("nan")
        last_peak_per_gpu: Dict[str, float] = {}
        last_performance: Dict[str, Any] = {}
<<<<<<< HEAD
        batch_settings = configuration["adaptive"]["dynamic_batch"]

        for local_epoch in range(1, epochs + 1):
=======
        batch_settings = dict(
            configuration["adaptive"]["dynamic_batch"]
        )
        baseline_dynamic_batch = bool(configuration.get(
            "_runtime_control_baseline", {}
        ).get("dynamic_batch", batch_settings["enabled"]))
        # Guarantee a rollback point even when the very first epoch is
        # interrupted before a validation checkpoint exists.
        if not os.path.isfile(paths["latest"]):
            initial_checkpoint = _checkpoint_payload(
                network, loss_record, task, model, optimizer, scheduler,
                scaler, state, configuration, batch_per_gpu,
                hyperparameters, round_context, len(records),
                dataset_hash, torch, candidate_name,
            )
            _save_checkpoint(torch, initial_checkpoint, paths["latest"])
        interrupted_epoch = False

        from air_core.training_controls import (
            apply_control_configuration,
            control_path,
            read_controls,
        )

        control_file = control_path(output_paths)
        default_controls = {
            "autonomous": bool(configuration["adaptive"]["enabled"]),
            "learning_rate": configuration["training"]["learning_rate"],
            "weight_decay": configuration["training"]["weight_decay"],
            "batch_per_gpu": batch_per_gpu,
        }
        last_auto_batch_enabled = None
        for local_epoch in range(1, epochs + 1):
            # Independent workers read an atomic snapshot. No CUDA operation
            # occurs in the GUI; mutations are safe only between epochs.
            current_controls = read_controls(control_file, default_controls)
            manual = not bool(current_controls["autonomous"])
            auto_batch_enabled = bool(current_controls.get(
                "auto_batch_enabled",
                configuration["hardware"]["auto_batch"]
                .get("enabled", True),
            ))
            batch_settings["enabled"] = (
                auto_batch_enabled and not manual
                and baseline_dynamic_batch
            )
            if auto_batch_enabled != last_auto_batch_enabled:
                process_log(
                    message_queue,
                    f"Automatic runtime batch sizing "
                    f"{'ON' if auto_batch_enabled else 'OFF'}; "
                    f"current batch {batch_per_gpu}/GPU "
                    "retained until a safe boundary.",
                )
                last_auto_batch_enabled = auto_batch_enabled
            if manual:
                apply_control_configuration(configuration, current_controls)
                for group in optimizer.param_groups:
                    group["lr"] = float(current_controls["learning_rate"])
                    group["weight_decay"] = float(
                        current_controls["weight_decay"]
                    )
                hyperparameters["learning_rate"] = float(
                    current_controls["learning_rate"]
                )
                hyperparameters["weight_decay"] = float(
                    current_controls["weight_decay"]
                )
                requested_batch = int(current_controls["batch_per_gpu"])
                # A previously detected OOM must not be undone by the same
                # unchanged manual setting on the restarted CUDA process.
                if state["batch_control_state"].get(
                    "last_reason"
                ) == "cuda_retry_reduction":
                    requested_batch = min(requested_batch, batch_per_gpu)
                if requested_batch != batch_per_gpu:
                    _shutdown_loader(training_loader)
                    _shutdown_loader(validation_loader)
                    batch_per_gpu = requested_batch
                    current_batch_for_exit = batch_per_gpu
                    training_loader, validation_loader, total_batch = (
                        rebuild_loaders(batch_per_gpu)
                    )
                    process_log(
                        message_queue,
                        f"Manual batch now {batch_per_gpu}/GPU.",
                    )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            if stop_event.is_set():
                reason = "stopped"
                break
            epoch_start = time.perf_counter()
            state["epoch"] += 1
            safe_queue_put(
                message_queue,
                (
                    "info",
                    {
                        "training": display_name,
                        "current_model": display_name,
                        "current_epoch": state["epoch"],
                    },
                ),
            )
            if local_ids:
                _reset_peak_memory(torch, local_ids)
            sampler = ResourceSampler(
                gpu_ids,
                resource_interval,
                producer_depth,
            )
            if bool(performance_settings.get("enabled", True)):
                sampler.start()
            (
                train_loss,
                train_profile,
                epoch_samples,
                epoch_steps,
            ) = _train_epoch(
                torch,
                active_model,
                model,
                optimizer,
                scaler,
                training_loader,
                task,
                loss_module,
                loss_parameters,
                device,
                amp_enabled,
                configuration,
                stop_event,
            )
            if stop_event.is_set():
                sampler.stop()
<<<<<<< HEAD
=======
                # The partial optimizer updates are deliberately discarded
                # on resume by retaining the previous completed checkpoint.
                state["epoch"] -= 1
                interrupted_epoch = True
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                reason = "stopped"
                break
            (
                validation_loss,
                metrics,
                preview,
                hard_samples,
                validation_time,
            ) = _validate(
                torch,
                active_model,
                validation_loader,
                task,
                loss_module,
                loss_parameters,
                device,
                amp_enabled,
                configuration,
                stop_event,
            )
            resource_profile = sampler.stop()
<<<<<<< HEAD
=======
            if stop_event.is_set():
                state["epoch"] -= 1
                interrupted_epoch = True
                reason = "stopped"
                break
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            if local_ids:
                torch.cuda.synchronize(device)
                last_peak, last_peak_per_gpu = _peak_vram(
                    torch,
                    local_ids,
                )
            last_performance = _performance_record(
                train_profile,
                resource_profile,
                validation_time,
                last_peak,
            )
<<<<<<< HEAD
            scheduler.step(validation_loss)
=======
            if not manual:
                scheduler.step(validation_loss)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            hyperparameters["learning_rate"] = float(
                optimizer.param_groups[0]["lr"]
            )
            hyperparameters["weight_decay"] = float(
                optimizer.param_groups[0].get("weight_decay", 0.0)
            )
            state["samples_seen"] += int(epoch_samples)
            state["optimizer_steps"] += int(epoch_steps)
            state["training_time_seconds"] += float(
                last_performance.get("train_time", 0.0)
            )
            state["last_validation"] = validation_loss
            state["history"]["train"].append(train_loss)
            state["history"]["validation"].append(validation_loss)
            for key in (
                "psnr",
                "ssim",
                "mae",
                "edge_error",
                "gradient_error",
                "mask_dice",
            ):
                state["history"][key].append(float(metrics[key]))
            state["history"]["samples_seen"].append(state["samples_seen"])
            state["history"]["optimizer_steps"].append(
                state["optimizer_steps"]
            )
            state["history"]["batch_per_gpu"].append(batch_per_gpu)
            state["history"]["samples_per_second"].append(
                float(last_performance.get("samples_per_second", np.nan))
            )
            state["history"]["gpu_utilization"].append(
                float(last_performance.get("gpu_utilization_mean", np.nan))
            )
            state["history"]["vram_peak"].append(
                float(
                    last_performance.get(
                        "effective_vram_peak_percent",
                        np.nan,
                    )
                )
            )

            observed_vram = float(
                last_performance.get(
                    "effective_vram_peak_percent",
                    np.nan,
                )
            )
            next_batch, next_batch_state, batch_reason = (
                observe_vram_and_adjust(
                    state.get("batch_control_state", {}),
                    batch_per_gpu,
                    observed_vram,
                    batch_settings,
                )
            )
            state["batch_control_state"] = next_batch_state
            checkpoint = _checkpoint_payload(
                network,
                loss_record,
                task,
                model,
                optimizer,
                scheduler,
                scaler,
                state,
                configuration,
                batch_per_gpu,
                hyperparameters,
                round_context,
                len(records),
                dataset_hash,
                torch,
                candidate_name,
            )
            if bool(configuration["application"]["checkpoint_every_epoch"]):
                _save_checkpoint(torch, checkpoint, paths["latest"])
            if validation_loss < state["best_validation"]:
                state["best_validation"] = validation_loss
                checkpoint["best_validation"] = validation_loss
                _save_checkpoint(torch, checkpoint, paths["best"])
                _save_checkpoint(torch, checkpoint, paths["latest"])

            save_preview = bool(
                configuration["preview"]["save_validation_preview"]
            )
            if preview and save_preview:
                preview_input = preview["image"]
                preview_target = preview["target"]
                preview_restored = preview["restored"]
                preview_probability = preview["mask"]
                preview_kind = "validation"
                preview_source = str(preview.get("identifier", "sample"))
                if real_data_root:
                    try:
                        preview_input, preview_source = load_real_preview_plane(
                            real_data_root,
                            state["epoch"],
                            configuration,
                        )
                        (
                            preview_restored,
                            preview_probability,
                        ) = predict_real_plane_tiled(
                            torch,
                            active_model,
                            preview_input,
                            device,
                            amp_enabled,
                            configuration,
                            stop_event,
                            _required_multiple(module),
                            _autocast_context,
                        )
                        preview_target = None
                        preview_kind = "real"
                    except Exception as exc:
                        process_log(
                            message_queue,
                            "Real-data preview is unavailable; using the "
                            f"validation sample instead: {exc}",
                        )
                preview_path = next_preview_path(
                    output_paths["previews"],
                    preview_kind,
                    candidate_name,
                    state["epoch"],
                    preview_source,
                )
                save_restoration_preview(
                    preview_path,
                    preview_input,
                    preview_target,
                    preview_restored,
                    confidence_from_probability(preview_probability),
                    task,
                    configuration,
                    preview_source,
                )
                safe_queue_put(message_queue, ("preview", preview_path))

            elapsed = time.perf_counter() - epoch_start
            record = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "round": current_round,
                "task": task,
                "candidate_id": candidate_name,
                "candidate_display_name": display_name,
                "network": network.name,
                "network_display_name": network.display_name,
                "loss": loss_record.name,
                "loss_display_name": loss_record.display_name,
                "epoch": state["epoch"],
                "dataset_images": len(records),
                "epochs_in_round": epochs,
                "new_series_target": round_context.get("new_series", 0),
                "difficulty": round_context.get("difficulty", ""),
                "patch_size": int(configuration["training"]["patch_size"]),
                "base_channels": int(
                    configuration["training"]["base_channels"]
                ),
                "batch_per_gpu": batch_per_gpu,
                "next_batch_per_gpu": next_batch,
                "batch_adjustment_reason": batch_reason,
                "gpu_count": gpu_count,
                "total_batch": total_batch,
                "peak_vram_percent": last_peak,
                "samples_per_epoch_target": samples_per_epoch,
                "samples_per_candidate_target": samples_per_candidate,
                "samples_seen_before_round": samples_seen_before,
                "target_samples_seen": target_samples_seen,
                "samples_seen_epoch": epoch_samples,
                "samples_seen_total": state["samples_seen"],
                "optimizer_steps_epoch": epoch_steps,
                "optimizer_steps_total": state["optimizer_steps"],
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "hyperparameters": hyperparameters,
                "performance": last_performance,
                "epoch_wall_time": elapsed,
                **last_performance,
                **metrics,
            }
            append_jsonl(paths["history"], record)
            append_training_overview(output_paths, record)
            process_log(
                message_queue,
                f"{display_name} epoch {state['epoch']}: "
                f"samples={epoch_samples}, train={train_loss:.6f}, "
                f"val={validation_loss:.6f}, "
                f"GPU={last_performance.get('gpu_utilization_mean', np.nan):.1f}%, "
                f"VRAM={observed_vram:.1f}%, "
                f"batch={batch_per_gpu}/GPU -> {next_batch}/GPU "
                f"({batch_reason}), time={elapsed:.1f}s.",
            )
            epoch_payload = {
                "candidate_id": candidate_name,
                "candidate_display_name": display_name,
                "network": network.name,
                "display_name": network.display_name,
                "loss": loss_record.name,
                "loss_display_name": loss_record.display_name,
                "epoch": state["epoch"],
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "best_validation": state["best_validation"],
                "psnr": metrics["psnr"],
                "ssim": metrics["ssim"],
                "mae": metrics["mae"],
                "mask_dice": metrics["mask_dice"],
                "batch_per_gpu": batch_per_gpu,
                "next_batch_per_gpu": next_batch,
                "batch_adjustment_reason": batch_reason,
                "batch_control_state": next_batch_state,
                "peak_vram_percent": last_peak,
                "peak_vram_per_gpu": last_peak_per_gpu,
                "patch_size": int(configuration["training"]["patch_size"]),
                "base_channels": int(
                    configuration["training"]["base_channels"]
                ),
                "samples_seen_epoch": epoch_samples,
                "samples_seen_total": state["samples_seen"],
                "optimizer_steps_epoch": epoch_steps,
                "optimizer_steps_total": state["optimizer_steps"],
                "samples_per_candidate_target": samples_per_candidate,
                "samples_seen_before_round": samples_seen_before,
                "target_samples_seen": target_samples_seen,
                "performance": last_performance,
                "hyperparameters": _copy_dict(hyperparameters),
                "history": state["history"],
                "hard_samples": hard_samples,
            }
            safe_queue_put(message_queue, ("epoch", epoch_payload))
            last_metrics = metrics
            last_hard_samples = hard_samples

            if next_batch != batch_per_gpu and local_epoch < epochs:
                process_log(
                    message_queue,
                    f"{display_name}: rebuilding DataLoaders for the "
                    f"conservative batch change {batch_per_gpu} -> "
                    f"{next_batch}/GPU.",
                )
                _shutdown_loader(training_loader)
                _shutdown_loader(validation_loader)
                batch_per_gpu = next_batch
                current_batch_for_exit = batch_per_gpu
                training_loader, validation_loader, total_batch = (
                    rebuild_loaders(batch_per_gpu)
                )

        final_checkpoint = _checkpoint_payload(
            network,
            loss_record,
            task,
            model,
            optimizer,
            scheduler,
            scaler,
            state,
            configuration,
            batch_per_gpu,
            hyperparameters,
            round_context,
            len(records),
            dataset_hash,
            torch,
            candidate_name,
        )
<<<<<<< HEAD
        _save_checkpoint(torch, final_checkpoint, paths["latest"])
=======
        if not interrupted_epoch:
            _save_checkpoint(torch, final_checkpoint, paths["latest"])
        else:
            process_log(
                message_queue,
                "Controlled stop: incomplete epoch discarded; the last "
                "completed checkpoint remains available for Resume.",
            )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        safe_queue_put(
            message_queue,
            (
                "result",
                {
                    "candidate_id": candidate_name,
                    "candidate_display_name": display_name,
                    "network": network.name,
                    "display_name": network.display_name,
                    "loss": loss_record.name,
                    "loss_display_name": loss_record.display_name,
                    "epoch": state["epoch"],
                    "validation_loss": state["last_validation"],
                    "best_validation": state["best_validation"],
                    "batch_per_gpu": batch_per_gpu,
                    "batch_control_state": state["batch_control_state"],
                    "peak_vram_percent": last_peak,
                    "peak_vram_per_gpu": last_peak_per_gpu,
                    "patch_size": int(configuration["training"]["patch_size"]),
                    "base_channels": int(
                        configuration["training"]["base_channels"]
                    ),
                    "samples_seen_total": state["samples_seen"],
                    "optimizer_steps_total": state["optimizer_steps"],
                    "samples_per_candidate_target": samples_per_candidate,
                "samples_seen_before_round": samples_seen_before,
                "target_samples_seen": target_samples_seen,
                    "performance": last_performance,
                    "hyperparameters": _copy_dict(hyperparameters),
                    "history": state["history"],
                    "hard_samples": last_hard_samples,
                    **last_metrics,
                },
            ),
        )
        _shutdown_loader(training_loader)
        _shutdown_loader(validation_loader)
    except BaseException as exc:
        reason = _failure_reason(exc)
        safe_queue_put(
            message_queue,
            (
                "worker_error",
                {
                    "candidate_id": candidate_name,
                    "network": network.name,
                    "loss": loss_record.name,
                    "reason": reason,
                    "message": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
            ),
        )
    finally:
        safe_queue_put(
            message_queue,
            (
                "worker_exit",
                {
                    "candidate_id": candidate_name,
                    "network": network.name,
                    "loss": loss_record.name,
                    "reason": reason,
                    "batch_per_gpu": current_batch_for_exit,
                },
            ),
        )
