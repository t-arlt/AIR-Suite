"""Isolated per-network training process.

PyTorch is imported only after ``CUDA_VISIBLE_DEVICES`` has been set. The GUI
and controller therefore never own a CUDA context. Each CNN round runs in a
fresh child process so OOM and launch failures cannot poison later rounds.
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
    np.random.seed(seed)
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


def _new_state() -> Dict[str, Any]:
    return {
        "epoch": 0,
        "best_validation": float("inf"),
        "last_validation": float("inf"),
        "history": {
            "train": [],
            "validation": [],
            "psnr": [],
            "ssim": [],
            "mae": [],
            "edge_error": [],
            "gradient_error": [],
            "mask_dice": [],
        },
    }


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
    path: str,
    task: str,
    network: PluginRecord,
    loss_record: PluginRecord,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    message_queue: Any,
) -> Dict[str, Any]:
    """Load a compatible checkpoint and handle loss changes safely."""
    from air_trainer.training.checkpoints import strip_module_prefix

    state = _new_state()
    if not os.path.isfile(path):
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
        if loss_changed:
            process_log(
                message_queue,
                "The loss function changed; model weights were loaded, "
                "while optimizer, scheduler and AMP scaler were reset.",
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
        state["epoch"] = int(checkpoint.get("epoch", 0))
        state["best_validation"] = float(
            checkpoint.get("best_validation", float("inf"))
        )
        state["last_validation"] = float(
            checkpoint.get("last_validation", float("inf"))
        )
        loaded_history = checkpoint.get("history", {})
        for key in state["history"]:
            state["history"][key] = list(loaded_history.get(key, []))
        process_log(
            message_queue,
            f"Checkpoint loaded at epoch {state['epoch']}.",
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
) -> Dict[str, Any]:
    """Build a complete, restartable checkpoint payload."""
    from air_core.normalization import NormalizationPolicy
    from air_core.provenance import build_checkpoint_provenance
    from air_core.version import PROVENANCE_SCHEMA_VERSION
    from air_core.tasks import get_task_spec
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
        "best_validation": state["best_validation"],
        "last_validation": state["last_validation"],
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
    """Save a checkpoint and its human-readable provenance sidecar."""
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
) -> float:
    """Train one epoch with the selected loss-function plug-in."""
    active_model.train()
    accumulated = 0.0
    batch_count = 0
    for batch in loader:
        if stop_event.is_set():
            break
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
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
        if not torch.isfinite(loss):
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(),
            float(configuration["hardware"]["gradient_clip"]),
        )
        scaler.step(optimizer)
        scaler.update()
        accumulated += float(loss.detach().cpu())
        batch_count += 1
    return accumulated / max(1, batch_count)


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
]:
    """Validate one epoch with the selected loss-function plug-in."""
    from air_trainer.training.objectives import quality_metrics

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
            current_batch = images.shape[0]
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
    return loss_sum / divisor, aggregate, preview, hard_samples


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


def model_training_process_entry(
    payload: Dict[str, Any],
    stop_event: Any,
    message_queue: Any,
) -> None:
    """Train one selected CNN in a fresh CPU/CUDA process."""
    network = PluginRecord.from_dict(payload["network"])
    loss_record = PluginRecord.from_dict(payload["loss"])
    gpu_ids = [int(value) for value in payload.get("gpu_ids", [])]
    _set_visible_devices(gpu_ids)
    reason = "success"
    try:
        process_log(
            message_queue,
            f"{network.name}: training process started; importing PyTorch.",
        )
        import torch
        import torch.nn as nn

        process_log(message_queue, f"{network.name}: PyTorch imported.")

        from air_trainer.core.dataset_index import (
            scan_training_records,
            scan_training_sources,
        )
        from air_trainer.core.plugin_registry import import_plugin_module
        from air_trainer.training.checkpoints import (
            append_jsonl,
            atomic_torch_save,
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
        hyperparameters = {
            key: float(value)
            for key, value in payload.get("hyperparameters", {}).items()
        }
        round_context = dict(payload.get("round_context", {}))
        current_round = int(round_context.get("round", 0))
        _seed_everything(
            torch,
            int(configuration["application"]["seed"])
            + int(network.file_hash[:8], 16)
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
                "The selected loss plug-in has no loss_per_sample() "
                "function."
            )
        from air_trainer.config.manager import deep_merge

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
        cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if mode == "cpu" or cuda_count <= 0:
            device = torch.device("cpu")
            local_ids: List[int] = []
            amp_enabled = False
            process_log(message_queue, f"{network.name}: CPU training.")
        else:
            torch.cuda.set_device(0)
            device = torch.device("cuda:0")
            local_ids = list(range(cuda_count))
            amp_enabled = bool(configuration["hardware"]["use_amp"])
            process_log(
                message_queue,
                f"{network.name}: CUDA on physical GPUs {gpu_ids}; "
                f"local IDs {local_ids}.",
            )
        scaler = _create_grad_scaler(torch, amp_enabled)
        paths = checkpoint_paths(output_paths, network.name)
        state = _load_checkpoint(
            torch,
            paths["latest"],
            task,
            network,
            loss_record,
            model,
            optimizer,
            scheduler,
            scaler,
            message_queue,
        )
        if not hyperparameters:
            hyperparameters = {
                "learning_rate": float(configuration["training"]["learning_rate"]),
                "weight_decay": float(configuration["training"]["weight_decay"]),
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
                f"Only {len(records)} complete IMAGE/GT pairs were "
                f"found; the minimum is {minimum}."
            )
        from air_core.provenance import dataset_manifest_hash

        dataset_hash = dataset_manifest_hash(records)
        model.to(device)
        _optimizer_to_device(torch, optimizer, device)
        gpu_count = max(1, len(local_ids))
        total_batch = batch_per_gpu * gpu_count
        difficulty_manifest = _load_json_dict(
            str(payload.get("difficulty_manifest_path", ""))
        )
        training_loader, validation_loader = build_data_loaders(
            records,
            configuration,
            total_batch,
            device.type == "cuda",
            _required_multiple(module),
            difficulty_manifest=difficulty_manifest,
            current_round=current_round,
        )
        active_model: nn.Module = model
        if len(local_ids) > 1:
            active_model = nn.DataParallel(
                model,
                device_ids=local_ids,
                output_device=0,
            )
        process_log(
            message_queue,
            f"{network.display_name}: {len(records)} images, "
            f"patch {configuration['training']['patch_size']}, "
            f"base channels {configuration['training']['base_channels']}, "
            f"Batch {batch_per_gpu}/GPU ({total_batch} total).",
        )
        last_metrics: Dict[str, float] = {}
        last_hard_samples: List[Dict[str, Any]] = []
        last_peak = float("nan")
        last_peak_per_gpu: Dict[str, float] = {}
        for local_epoch in range(1, epochs + 1):
            if stop_event.is_set():
                reason = "stopped"
                break
            epoch_start = time.time()
            state["epoch"] += 1
            safe_queue_put(
                message_queue,
                (
                    "info",
                    {
                        "training": (
                            f"{network.display_name}: Epoch "
                            f"{state['epoch']}"
                        ),
                        "current_model": network.display_name,
                        "current_epoch": state["epoch"],
                    },
                ),
            )
            if local_ids:
                _reset_peak_memory(torch, local_ids)
            train_loss = _train_epoch(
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
                reason = "stopped"
                break
            (
                validation_loss,
                metrics,
                preview,
                hard_samples,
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
            if local_ids:
                torch.cuda.synchronize(device)
                last_peak, last_peak_per_gpu = _peak_vram(
                    torch,
                    local_ids,
                )
            scheduler.step(validation_loss)
            hyperparameters["learning_rate"] = float(
                optimizer.param_groups[0]["lr"]
            )
            hyperparameters["weight_decay"] = float(
                optimizer.param_groups[0].get("weight_decay", 0.0)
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
                            "Real-data preview is unavailable; using "
                            f"the validation sample instead: {exc}",
                        )
                preview_path = next_preview_path(
                    output_paths["previews"],
                    preview_kind,
                    network.name,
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
            elapsed = time.time() - epoch_start
            record = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "round": current_round,
                "task": task,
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
                "gpu_count": gpu_count,
                "total_batch": total_batch,
                "peak_vram_percent": last_peak,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "hyperparameters": hyperparameters,
                **metrics,
            }
            append_jsonl(paths["history"], record)
            append_training_overview(output_paths, record)
            process_log(
                message_queue,
                f"{network.display_name} Epoch {state['epoch']}: "
                f"train={train_loss:.6f}, val={validation_loss:.6f}, "
                f"PSNR={metrics['psnr']:.3f}, "
                f"SSIM={metrics['ssim']:.4f}, "
                f"VRAM peak={last_peak:.1f}%, time={elapsed:.1f}s.",
            )
            epoch_payload = {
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
                "peak_vram_percent": last_peak,
                "peak_vram_per_gpu": last_peak_per_gpu,
                "patch_size": int(configuration["training"]["patch_size"]),
                "base_channels": int(
                    configuration["training"]["base_channels"]
                ),
                "hyperparameters": copy_dict(hyperparameters),
                "history": state["history"],
                "hard_samples": hard_samples,
            }
            safe_queue_put(message_queue, ("epoch", epoch_payload))
            last_metrics = metrics
            last_hard_samples = hard_samples
        _save_checkpoint(
            torch,
            _checkpoint_payload(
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
            ),
            paths["latest"],
        )
        safe_queue_put(
            message_queue,
            (
                "result",
                {
                    "network": network.name,
                    "display_name": network.display_name,
                    "loss": loss_record.name,
                    "loss_display_name": loss_record.display_name,
                    "epoch": state["epoch"],
                    "validation_loss": state["last_validation"],
                    "best_validation": state["best_validation"],
                    "batch_per_gpu": batch_per_gpu,
                    "peak_vram_percent": last_peak,
                    "peak_vram_per_gpu": last_peak_per_gpu,
                    "patch_size": int(
                        configuration["training"]["patch_size"]
                    ),
                    "base_channels": int(
                        configuration["training"]["base_channels"]
                    ),
                    "hyperparameters": copy_dict(hyperparameters),
                    "history": state["history"],
                    "hard_samples": last_hard_samples,
                    **last_metrics,
                },
            ),
        )
    except BaseException as exc:
        reason = _failure_reason(exc)
        safe_queue_put(
            message_queue,
            (
                "worker_error",
                {
                    "network": network.name,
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
                    "network": network.name,
                    "reason": reason,
                    "batch_per_gpu": int(payload.get("batch_per_gpu", 1)),
                },
            ),
        )


def copy_dict(values: Dict[str, Any]) -> Dict[str, Any]:
    """Return a primitive dictionary safe for multiprocessing queues."""
    return {str(key): value for key, value in values.items()}
