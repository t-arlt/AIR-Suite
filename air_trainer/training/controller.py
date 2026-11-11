"""CPU controller coordinating generator pools and isolated model workers."""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
import queue
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from air_core.batch_control import initialize_batch_state
from air_core.training_budget import (
    candidate_id,
    candidate_label,
    equal_cumulative_sample_budgets,
    equal_sample_budget,
)
from air_trainer.config.manager import (
    deep_merge,
    load_configuration,
    save_json_atomic,
)
from air_trainer.constants import (
    DATA_MODE_EXISTING,
    EXISTING_DATA_MODES,
    GENERATION_DATA_MODES,
)
from air_trainer.core.dataset_index import scan_training_sources
from air_trainer.core.messages import safe_queue_put
from air_trainer.core.paths import (
    build_dataset_paths,
    build_output_paths,
    ensure_directories,
)
from air_trainer.core.plugin_registry import PluginRecord
from air_trainer.generation.producer import GeneratedSeries, GeneratorPool
from air_trainer.training.adaptive_strategy import (
    apply_hyperparameters_to_configuration,
    build_generation_policy,
    difficulty_manifest_path,
    generation_policy_path,
    load_adaptive_state,
    network_hyperparameters,
    plan_training_round,
    prune_generated_dataset,
    rollback_to_best_checkpoint,
    save_adaptive_state,
    select_base_channels,
    select_networks_for_round,
    update_after_round,
    update_difficulty_manifest,
)
from air_trainer.training.batch_probe import find_safe_batch_plan
from air_trainer.training.model_worker import model_training_process_entry
from air_trainer.version import APP_CREDIT, APP_VERSION


def _read_control_gpu_ids(
    control_queue: Any,
    current: Sequence[int],
) -> List[int]:
    updated = list(current)
    while True:
        try:
            command = control_queue.get_nowait()
        except queue.Empty:
            break
        except Exception:
            break
        if isinstance(command, dict) and "gpu_ids" in command:
            updated = sorted({int(value) for value in command["gpu_ids"]})
    return updated


def _finite_or_inf(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("inf")
    return number if np.isfinite(number) else float("inf")


def _model_rows(model_state: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = sorted(
        model_state.values(),
        key=lambda item: (
            _finite_or_inf(item.get("validation_loss")),
            str(item.get("candidate_id", "")),
        ),
    )
    fields = (
        "candidate_id",
        "candidate_display_name",
        "network",
        "display_name",
        "loss",
        "loss_display_name",
        "epoch",
        "validation_loss",
        "best_validation",
        "psnr",
        "ssim",
        "mae",
        "mask_dice",
        "batch_per_gpu",
        "patch_size",
        "base_channels",
        "samples_seen_total",
        "samples_per_candidate_target",
        "optimizer_steps_total",
        "peak_vram_percent",
    )
    rows = []
    for rank, item in enumerate(ordered, start=1):
        row = {field: item.get(field) for field in fields}
        row["rank"] = rank
        rows.append(row)
    return rows


def _gui_model_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(payload)
    result.pop("hard_samples", None)
    return result


def _receive_nowait(source: Any) -> Any:
    poll_method = getattr(source, "poll", None)
    recv_method = getattr(source, "recv", None)
    if callable(poll_method) and callable(recv_method):
        if not poll_method(0.0):
            raise queue.Empty
        try:
            return recv_method()
        except EOFError as exc:
            raise queue.Empty from exc
    return source.get_nowait()


def _relay_worker_messages(
    source_queue: Any,
    target_queue: Any,
    model_state: Dict[str, Dict[str, Any]],
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    exit_reason = ""
    error_payload: Dict[str, Any] = {}
    last_result: Dict[str, Any] = {}
    while True:
        try:
            message_type, payload = _receive_nowait(source_queue)
        except queue.Empty:
            break
        except Exception:
            break
        if message_type == "worker_exit" and isinstance(payload, dict):
            exit_reason = str(payload.get("reason", ""))
            continue
        if message_type == "worker_error" and isinstance(payload, dict):
            error_payload = dict(payload)
            safe_queue_put(target_queue, ("log", payload.get("message", "")))
            continue
        if message_type in {"epoch", "result"} and isinstance(payload, dict):
            key = str(
                payload.get("candidate_id")
                or payload.get("network", "")
            )
            if key:
                model_state[key] = dict(payload)
            if message_type == "result":
                last_result = dict(payload)
            safe_queue_put(
                target_queue,
                ("model_update", _gui_model_payload(payload)),
            )
            safe_queue_put(
                target_queue,
                ("model_rows", _model_rows(model_state)),
            )
            continue
        safe_queue_put(target_queue, (message_type, payload))
    return exit_reason, error_payload, last_result


def _wait_for_generated_series(
    producer: GeneratorPool,
    required: int,
    stop_event: Any,
    message_queue: Any,
) -> None:
    collected = 0
    while collected < required and not stop_event.is_set():
        safe_queue_put(
            message_queue,
            ("status", f"Data generation {collected}/{required} series"),
        )
        try:
            notification = producer.notification_queue.get(timeout=0.25)
        except queue.Empty:
            continue
        producer.mark_notification_consumed()
        if notification.error:
            raise RuntimeError(
                "The generator plug-in failed:\n" + notification.error
            )
        collected += 1
        safe_queue_put(
            message_queue,
            (
                "log",
                f"New series {collected}/{required}: "
                f"{notification.saved_images} images in "
                f"{notification.generation_seconds:.1f} s "
                f"(worker {notification.worker_id + 1}).",
            ),
        )


def _run_candidate_worker(
    network: PluginRecord,
    loss_record: PluginRecord,
    task: str,
    configuration: Dict[str, Any],
    output_paths: Dict[str, str],
    dataset_paths: Dict[str, str],
    dataset_sources: Sequence[Dict[str, Any]],
    real_data_root: str,
    gpu_ids: Sequence[int],
    epochs: int,
    batch_per_gpu: int,
    hyperparameters: Dict[str, float],
    round_context: Dict[str, Any],
    batch_control_state: Dict[str, Any],
    producer_queue_depth: Any,
    stop_event: Any,
    message_queue: Any,
    model_state: Dict[str, Dict[str, Any]],
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    candidate_name = candidate_id(network.name, loss_record.name)
    payload = {
        "candidate_id": candidate_name,
        "configuration": configuration,
        "task": task,
        "network": network.to_dict(),
        "loss": loss_record.to_dict(),
        "output_paths": output_paths,
        "dataset_paths": dataset_paths,
        "dataset_sources": list(dataset_sources),
        "real_data_root": real_data_root,
        "gpu_ids": list(gpu_ids),
        "epochs": int(epochs),
        "batch_per_gpu": int(batch_per_gpu),
        "batch_control_state": dict(batch_control_state),
        "producer_queue_depth": producer_queue_depth,
        "hyperparameters": hyperparameters,
        "round_context": round_context,
        "difficulty_manifest_path": difficulty_manifest_path(output_paths),
    }
    cpu_mode = (
        not gpu_ids
        or str(configuration["hardware"]["device_mode"]).lower() == "cpu"
    )
    if cpu_mode:
        local_messages: "queue.Queue[Any]" = queue.Queue()
        model_training_process_entry(payload, stop_event, local_messages)
        exit_reason, error_payload, last_result = _relay_worker_messages(
            local_messages,
            message_queue,
            model_state,
        )
        return exit_reason or "success", error_payload, last_result

    context = mp.get_context("spawn")
    child_reader, child_writer = context.Pipe(duplex=False)
    process = context.Process(
        target=model_training_process_entry,
        args=(payload, stop_event, child_writer),
        name=f"candidate-{candidate_name}",
    )
    process.start()
    child_writer.close()
    exit_reason = ""
    error_payload: Dict[str, Any] = {}
    last_result: Dict[str, Any] = {}
    while process.is_alive():
        reason, error, result = _relay_worker_messages(
            child_reader,
            message_queue,
            model_state,
        )
        exit_reason = reason or exit_reason
        error_payload = error or error_payload
        last_result = result or last_result
        time.sleep(0.10)
    process.join(timeout=10.0)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5.0)
    reason, error, result = _relay_worker_messages(
        child_reader,
        message_queue,
        model_state,
    )
    exit_reason = reason or exit_reason
    error_payload = error or error_payload
    last_result = result or last_result
    exit_code = process.exitcode
    try:
        child_reader.close()
    except Exception:
        pass
    try:
        process.close()
    except Exception:
        pass
    if not exit_reason:
        exit_reason = "success" if exit_code == 0 else "error"
    if exit_code not in (0, None) and exit_reason == "success":
        exit_reason = "error"
    return exit_reason, error_payload, last_result


def _train_candidate_with_retries(
    network: PluginRecord,
    loss_record: PluginRecord,
    task: str,
    configuration: Dict[str, Any],
    output_paths: Dict[str, str],
    dataset_paths: Dict[str, str],
    dataset_sources: Sequence[Dict[str, Any]],
    real_data_root: str,
    gpu_ids: Sequence[int],
    epochs: int,
    batch_per_gpu: int,
    hyperparameters: Dict[str, float],
    round_context: Dict[str, Any],
    batch_control_state: Dict[str, Any],
    producer_queue_depth: Any,
    stop_event: Any,
    message_queue: Any,
    model_state: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    auto_batch = configuration["hardware"]["auto_batch"]
    retry_oom = bool(auto_batch.get("retry_training_oom", True))
    retry_cuda = bool(auto_batch.get("retry_cuda_error", True))
    maximum_retries = max(
        0,
        int(auto_batch.get("maximum_training_retries", 3)),
    )
    current_batch = max(1, int(batch_per_gpu))
    current_state = dict(batch_control_state)
    retry_count = 0
    while not stop_event.is_set():
        current_state["batch_per_gpu"] = current_batch
        reason, error, result = _run_candidate_worker(
            network,
            loss_record,
            task,
            configuration,
            output_paths,
            dataset_paths,
            dataset_sources,
            real_data_root,
            gpu_ids,
            epochs,
            current_batch,
            hyperparameters,
            round_context,
            current_state,
            producer_queue_depth,
            stop_event,
            message_queue,
            model_state,
        )
        if reason in {"success", "stopped"}:
            return result
        retryable = (reason == "oom" and retry_oom) or (
            reason == "cuda_error" and retry_cuda
        )
        if retryable and retry_count < maximum_retries:
            retry_count += 1
            previous = current_batch
            current_batch = max(1, current_batch // 2)
            current_state["batch_per_gpu"] = current_batch
            current_state["trend"] = "stable"
            current_state["measurements"] = []
            current_state["last_reason"] = "cuda_retry_reduction"
            error_name = "training OOM" if reason == "oom" else "CUDA error"
            label = candidate_label(
                network.display_name,
                loss_record.display_name,
            )
            safe_queue_put(
                message_queue,
                (
                    "log",
                    f"{label}: "
                    f"{error_name}. Fresh process {retry_count}/"
                    f"{maximum_retries} with {current_batch}/GPU instead "
                    f"of {previous}/GPU. The faulty CUDA context was "
                    "terminated completely.",
                ),
            )
            continue
        details = error.get("traceback") or error.get("message") or reason
        raise RuntimeError(
            f"Candidate process {network.name}/{loss_record.name} failed "
            f"({reason}):\n{details}"
        )
    return {}


def _all_hard_samples(
    model_state: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for result in model_state.values():
        items = result.get("hard_samples", [])
        if isinstance(items, list):
            samples.extend(item for item in items if isinstance(item, dict))

    def hard_loss(item: Dict[str, Any]) -> float:
        try:
            value = float(item.get("loss", float("-inf")))
        except (TypeError, ValueError):
            return float("-inf")
        return value if np.isfinite(value) else float("-inf")

    samples.sort(key=hard_loss, reverse=True)
    unique: Dict[str, Dict[str, Any]] = {}
    for item in samples:
        identifier = str(item.get("id", ""))
        if identifier and identifier not in unique:
            unique[identifier] = item
    return list(unique.values())[:128]


def training_controller_process_entry(
    parameter_path: str,
    options: Dict[str, Any],
    initial_gpu_ids: List[int],
    stop_event: Any,
    message_queue: Any,
    control_queue: Any,
) -> None:
    """Coordinate asynchronous generation and fair candidate training."""
    producer: Optional[GeneratorPool] = None
    generator_record: Optional[PluginRecord] = None
    generator_parameters: Dict[str, Any] = {}
    configuration: Dict[str, Any] = {}
    state: Dict[str, Any] = {}
    output_paths: Dict[str, str] = {}
    try:
        configuration = load_configuration(parameter_path)
        snapshot = options.get("configuration")
        if isinstance(snapshot, dict):
            configuration = deep_merge(configuration, snapshot)
<<<<<<< HEAD
=======
        from air_core.training_controls import (
            apply_control_configuration,
            control_path,
            read_controls,
        )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        task = str(options["task"])
        from air_core.tasks import get_task_spec

        task_spec = get_task_spec(task)
        data_mode = str(options["data_mode"])
        output_paths = build_output_paths(str(options["work_root"]), task)
        ensure_directories(output_paths)
<<<<<<< HEAD
=======
        controls_file = control_path(output_paths)
        fallback_controls = {
            "autonomous": bool(configuration["adaptive"]["enabled"]),
            "learning_rate": configuration["training"]["learning_rate"],
            "weight_decay": configuration["training"]["weight_decay"],
            "batch_per_gpu": configuration["hardware"]["batch_per_gpu"],
            "auto_batch_enabled": configuration["hardware"]
            ["auto_batch"].get("enabled", True),
        }
        calibrated_this_session = set()
        if bool(options.get("initialize_training_controls", False)):
            from air_core.training_controls import write_controls

            write_controls(controls_file, fallback_controls)
        apply_control_configuration(
            configuration, read_controls(controls_file, fallback_controls)
        )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        existing_dataset_root = str(
            options.get("existing_dataset_root", "")
        ).strip()
        real_data_root = str(options.get("real_data_root", "")).strip()
        generated_dataset_paths = build_dataset_paths(output_paths["dataset"])
        training_sources: List[Dict[str, Any]] = []
        if data_mode in EXISTING_DATA_MODES:
            existing_dataset_paths = build_dataset_paths(existing_dataset_root)
            training_sources.append(
                {"label": "existing", "paths": existing_dataset_paths}
            )
        if data_mode in GENERATION_DATA_MODES:
            ensure_directories(generated_dataset_paths)
            training_sources.append(
                {"label": "generated", "paths": generated_dataset_paths}
            )
        if not training_sources:
            raise RuntimeError(f"Unknown data mode: {data_mode}")
        dataset_paths = (
            generated_dataset_paths
            if data_mode in GENERATION_DATA_MODES
            else training_sources[0]["paths"]
        )
        networks = [
            PluginRecord.from_dict(item) for item in options["networks"]
        ]
        if not networks:
            raise RuntimeError("No CNN plug-in was selected.")
        loss_items = options.get("losses")
        if not isinstance(loss_items, list):
            legacy_loss = options.get("loss")
            loss_items = [legacy_loss] if legacy_loss else []
        losses = [
            PluginRecord.from_dict(item)
            for item in loss_items
            if isinstance(item, dict)
        ]
        losses = [item for item in losses if item.supports(task)]
        if not losses:
            raise RuntimeError("No task-compatible loss plug-in was selected.")
        current_gpu_ids = sorted({int(value) for value in initial_gpu_ids})
        model_state: Dict[str, Dict[str, Any]] = {}
        state = load_adaptive_state(output_paths, task, configuration)
        selected_channels = select_base_channels(
            configuration,
            current_gpu_ids,
            state,
        )
        save_adaptive_state(output_paths, state)
        safe_queue_put(
            message_queue,
            (
                "log",
                f"Adaptive network width: {selected_channels} base channels.",
            ),
        )
        if data_mode in GENERATION_DATA_MODES:
            generator_record = PluginRecord.from_dict(options["generator"])
            generator_parameters = configuration["generator"][
                "parameters"
            ].get(generator_record.name, {})
            producer = GeneratorPool(
                generator_record,
                generator_parameters,
                dataset_paths,
                output_paths,
                configuration,
                stop_event,
                message_queue,
            )
            producer.start()
        run_start = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        training_round = int(state.get("round", 0))
        safe_queue_put(
            message_queue,
            (
                "info",
                {
                    "cycle": training_round,
                    "training": "Controller ready",
                    "start_time": run_start,
                    "dataset_count": len(
                        scan_training_sources(training_sources)
                    ),
                    "current_model": "–",
                    "task": task,
                },
            ),
        )
        safe_queue_put(
            message_queue,
            (
                "log",
                f"Version {APP_VERSION} · {APP_CREDIT}; "
                f"task={task_spec.display_name}; data_mode={data_mode}; "
                f"losses={','.join(item.name for item in losses)}.",
            ),
        )
        safe_queue_put(
            message_queue,
            ("strategy_update", {"history": state.get("history", [])}),
        )
        first_round = True
        maximum_rounds = int(
            configuration["application"].get("max_training_rounds", 0)
        )
        continuous = bool(
            configuration["application"].get("continuous_training", True)
        )
        while not stop_event.is_set():
<<<<<<< HEAD
=======
            apply_control_configuration(
                configuration,
                read_controls(controls_file, fallback_controls),
            )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
            requested_gpu_ids = _read_control_gpu_ids(
                control_queue,
                current_gpu_ids,
            )
            if requested_gpu_ids != current_gpu_ids:
                save_adaptive_state(output_paths, state)
                safe_queue_put(
                    message_queue,
                    (
                        "process_exit",
                        {
                            "reason": "gpu_restart",
                            "gpu_ids": requested_gpu_ids,
                        },
                    ),
                )
                return
            selected_channels = select_base_channels(
                configuration,
                current_gpu_ids,
                state,
            )
            records = scan_training_sources(training_sources)
            if data_mode in GENERATION_DATA_MODES:
                prune_generated_dataset(
                    generated_dataset_paths,
                    output_paths,
                    configuration,
                    training_round,
                    lambda value: safe_queue_put(
                        message_queue,
                        ("log", value),
                    ),
                )
                records = scan_training_sources(training_sources)
            minimum = int(
                configuration["application"]["minimum_training_images"]
            )
            plan = plan_training_round(
                configuration,
                state,
                len(records),
                data_mode in GENERATION_DATA_MODES,
            )
            train_immediately = (
                first_round
                and bool(
                    configuration["training"]["train_immediately_on_resume"]
                )
                and len(records) >= minimum
            )
            if (
                data_mode in GENERATION_DATA_MODES
                and not train_immediately
                and producer is not None
            ):
                _wait_for_generated_series(
                    producer,
                    max(1, int(plan["new_series"])),
                    stop_event,
                    message_queue,
                )
            if stop_event.is_set():
                break
            records = scan_training_sources(training_sources)
            if len(records) < minimum:
                safe_queue_put(
                    message_queue,
                    (
                        "status",
                        f"Waiting for at least {minimum} training images",
                    ),
                )
                time.sleep(0.25)
                first_round = False
                continue
            training_round += 1
            if producer is not None:
                producer.set_cycle(training_round)
            plan = plan_training_round(
                configuration,
                state,
                len(records),
                data_mode in GENERATION_DATA_MODES,
            )
            plan["round"] = training_round
            plan["data_mode"] = data_mode
            plan["training_sources"] = [
                {
                    "label": str(source.get("label", "")),
                    "dataset_root": str(
                        source.get("paths", {}).get("dataset", "")
                    ),
                }
                for source in training_sources
            ]
            if generator_record is not None:
                plan["generator"] = {
                    "name": generator_record.name,
                    "display_name": generator_record.display_name,
                    "version": generator_record.version,
                    "file": os.path.basename(generator_record.path),
                    "file_hash": generator_record.file_hash,
                    "parameters": copy.deepcopy(generator_parameters),
                    "worker_count": int(
                        configuration["generator"].get(
                            "num_workers_gen",
                            4,
                        )
                    ),
                }
            else:
                plan["generator"] = {}
            round_configuration = copy.deepcopy(configuration)
            round_configuration["training"]["patch_size"] = int(
                plan["patch_size"]
            )
            round_configuration["training"]["base_channels"] = int(
                plan["base_channels"]
            )
            epochs = max(1, int(plan["epochs"]))
            budget = equal_sample_budget(
                len(records),
                float(
                    round_configuration["training"]["validation_fraction"]
                ),
                epochs,
                round_configuration["adaptive"].get(
                    "training_budget",
                    {},
                ),
            )
            plan.update(budget)
            safe_queue_put(
                message_queue,
                (
                    "info",
                    {
                        "cycle": training_round,
                        "training": (
                            f"{epochs} epoch(s), "
                            f"{budget['samples_per_candidate']} samples/"
                            "candidate"
                        ),
                        "start_time": run_start,
                        "dataset_count": len(records),
                        "current_model": "–",
                    },
                ),
            )
            round_networks = select_networks_for_round(
                networks,
                state,
                configuration,
                training_round,
            )
            candidate_names = [
                candidate_id(network.name, loss_record.name)
                for network in round_networks
                for loss_record in losses
            ]
            candidate_count = len(candidate_names)
            cumulative_budgets = equal_cumulative_sample_budgets(
                candidate_names,
                state.get("network_states", {}),
                int(budget["samples_per_candidate"]),
                epochs,
            )
            safe_queue_put(
                message_queue,
                (
                    "log",
                    f"Round {training_round}: {len(records)} images, "
                    f"{epochs} epoch(s), {candidate_count} CNN/loss "
                    f"candidate(s), equal budget "
                    f"{budget['samples_per_candidate']} samples each, "
                    f"patch {plan['patch_size']}, "
                    f"base channels {plan['base_channels']}.",
                ),
            )
            round_results: Dict[str, Dict[str, Any]] = {}
            for network in round_networks:
                for loss_record in losses:
                    if stop_event.is_set():
                        break
                    requested_gpu_ids = _read_control_gpu_ids(
                        control_queue,
                        current_gpu_ids,
                    )
                    if requested_gpu_ids != current_gpu_ids:
                        save_adaptive_state(output_paths, state)
                        safe_queue_put(
                            message_queue,
                            (
                                "process_exit",
                                {
                                    "reason": "gpu_restart",
                                    "gpu_ids": requested_gpu_ids,
                                },
                            ),
                        )
                        return
                    candidate_name = candidate_id(
                        network.name,
                        loss_record.name,
                    )
                    candidate_display = candidate_label(
                        network.display_name,
                        loss_record.display_name,
                    )
                    hyperparameters = network_hyperparameters(
                        state,
                        candidate_name,
                        task,
                        round_configuration,
                    )
<<<<<<< HEAD
=======
                    candidate_controls = read_controls(
                        controls_file, fallback_controls
                    )
                    auto_batch_enabled = bool(candidate_controls.get(
                        "auto_batch_enabled",
                        configuration["hardware"]["auto_batch"]
                        .get("enabled", True),
                    ))
                    if not candidate_controls["autonomous"]:
                        for key in ("learning_rate", "weight_decay"):
                            hyperparameters[key] = float(
                                candidate_controls[key]
                            )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                    effective_configuration = (
                        apply_hyperparameters_to_configuration(
                            round_configuration,
                            task,
                            hyperparameters,
                        )
                    )
                    safe_queue_put(
                        message_queue,
                        (
                            "info",
                            {
                                "cycle": training_round,
                                "training": "Isolated training process",
                                "start_time": run_start,
                                "dataset_count": len(records),
                                "current_model": candidate_display,
                            },
                        ),
                    )
                    safe_queue_put(
                        message_queue,
                        ("status", f"Training {candidate_display}"),
                    )
                    cache_path = os.path.join(
                        output_paths["cache"],
                        "auto_batch_cache.json",
                    )
<<<<<<< HEAD
                    batch_plan = find_safe_batch_plan(
                        network,
                        loss_record,
                        task,
                        effective_configuration,
                        current_gpu_ids,
                        cache_path,
                        lambda value: safe_queue_put(
                            message_queue,
                            ("log", value),
                        ),
                    )
=======
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                    candidate_state = state.setdefault(
                        "network_states",
                        {},
                    ).setdefault(candidate_name, {})
<<<<<<< HEAD
=======
                    previous = candidate_state.get(
                        "batch_control_state", {}
                    )
                    initial_probe = (
                        candidate_name not in calibrated_this_session
                    )
                    # The startup/resume check is independent of the
                    # runtime checkbox. Afterward OFF retains the last
                    # used batch instead of launching new CUDA probes.
                    effective_configuration["hardware"][
                        "auto_batch"
                    ]["enabled"] = auto_batch_enabled
                    if initial_probe or auto_batch_enabled:
                        batch_plan = find_safe_batch_plan(
                            network, loss_record, task,
                            effective_configuration, current_gpu_ids,
                            cache_path,
                            lambda value: safe_queue_put(
                                message_queue, ("log", value)
                            ),
                            force_probe=initial_probe,
                        )
                        calibrated_this_session.add(candidate_name)
                        if (not initial_probe and isinstance(previous, dict)
                                and previous.get("signature")
                                == batch_plan.get("signature")):
                            batch_plan["batch_per_gpu"] = max(
                                1, int(previous.get(
                                    "batch_per_gpu",
                                    batch_plan["batch_per_gpu"],
                                ))
                            )
                    else:
                        kept_batch = max(1, int(previous.get(
                            "batch_per_gpu",
                            effective_configuration["hardware"]
                            ["batch_per_gpu"],
                        )))
                        batch_plan = {
                            "batch_per_gpu": kept_batch,
                            "probed_maximum": max(kept_batch, int(
                                previous.get("probed_maximum", kept_batch)
                            )),
                            "signature": previous.get(
                                "signature", "retained"
                            ),
                        }
                        safe_queue_put(message_queue, (
                            "log", f"{candidate_display}: automatic "
                            "batch adjustment OFF; retained "
                            f"{kept_batch}/GPU (no further probing).",
                        ))
                    if initial_probe:
                        safe_queue_put(message_queue, (
                            "log", f"{candidate_display}: startup/resume "
                            "batch safety calibration completed; "
                            f"selected {batch_plan['batch_per_gpu']}/GPU. "
                            "Automatic runtime adjustment "
                            f"{'ON' if auto_batch_enabled else 'OFF'}.",
                        ))
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                    batch_per_gpu, batch_state, calibration_changed = (
                        initialize_batch_state(
                            candidate_state.get("batch_control_state"),
                            str(batch_plan["signature"]),
                            int(batch_plan["batch_per_gpu"]),
                            int(batch_plan["probed_maximum"]),
                            effective_configuration["adaptive"][
                                "dynamic_batch"
                            ],
                        )
                    )
                    candidate_state["batch_control_state"] = batch_state
                    if calibration_changed:
                        safe_queue_put(
                            message_queue,
                            (
                                "log",
                                f"{candidate_display}: new hardware/"
                                "architecture calibration; dynamic batch "
                                "measurements were reset.",
                            ),
                        )
<<<<<<< HEAD
=======
                    effective_configuration["adaptive"][
                        "dynamic_batch"
                    ]["enabled"] = (
                        bool(configuration.get(
                            "_runtime_control_baseline", {}
                        ).get("dynamic_batch", True))
                        and auto_batch_enabled
                        and bool(candidate_controls["autonomous"])
                    )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
                    candidate_plan = dict(plan)
                    candidate_plan.update(
                        cumulative_budgets.get(candidate_name, budget)
                    )
                    safe_queue_put(
                        message_queue,
                        (
                            "log",
                            f"{candidate_display}: fair cumulative target "
                            f"{candidate_plan.get('target_samples_seen', 0)} "
                            "samples; this round processes "
                            f"{candidate_plan['samples_per_candidate']}.",
                        ),
                    )
                    result = _train_candidate_with_retries(
                        network,
                        loss_record,
                        task,
                        effective_configuration,
                        output_paths,
                        dataset_paths,
                        training_sources,
                        real_data_root,
                        current_gpu_ids,
                        epochs,
                        batch_per_gpu,
                        hyperparameters,
                        candidate_plan,
                        batch_state,
                        producer.queue_depth if producer is not None else None,
                        stop_event,
                        message_queue,
                        model_state,
                    )
                    if result:
                        round_results[candidate_name] = result
                        candidate_state["batch_control_state"] = dict(
                            result.get("batch_control_state", batch_state)
                        )
                if stop_event.is_set():
                    break
            if stop_event.is_set():
                break
            hard_samples = _all_hard_samples(round_results)
            update_difficulty_manifest(
                output_paths,
                hard_samples,
                configuration,
                training_round,
            )
            update_result = update_after_round(
                state,
                configuration,
                task,
                training_round,
                plan,
                len(records),
                round_results,
            )
            for candidate_name in update_result["rollback_networks"]:
                if rollback_to_best_checkpoint(output_paths, candidate_name):
                    safe_queue_put(
                        message_queue,
                        (
                            "log",
                            f"{candidate_name}: hyperparameter trial "
                            "rejected; the best checkpoint was restored.",
                        ),
                    )
            policy = build_generation_policy(
                task,
                hard_samples,
                float(state.get("difficulty", 0.35)),
                training_round,
            )
            save_json_atomic(generation_policy_path(output_paths), policy)
            save_adaptive_state(output_paths, state)
            safe_queue_put(
                message_queue,
                ("strategy_update", {"history": state.get("history", [])}),
            )
            safe_queue_put(
                message_queue,
                ("status", f"Training round {training_round} completed"),
            )
            first_round = False
            if maximum_rounds > 0 and training_round >= maximum_rounds:
                break
            if not continuous:
                break
            if data_mode == DATA_MODE_EXISTING:
                time.sleep(0.5)
        save_adaptive_state(output_paths, state)
        safe_queue_put(
            message_queue,
            (
                "process_exit",
                {"reason": "stopped", "gpu_ids": current_gpu_ids},
            ),
        )
    except BaseException:
        if output_paths and state:
            try:
                save_adaptive_state(output_paths, state)
            except Exception:
                pass
        safe_queue_put(message_queue, ("error", traceback.format_exc()))
        safe_queue_put(
            message_queue,
            (
                "process_exit",
                {"reason": "error", "gpu_ids": initial_gpu_ids},
            ),
        )
    finally:
        if producer is not None:
            producer.request_stop()
            join_timeout = 12.0
            try:
                join_timeout = float(
                    configuration["generator"].get(
                        "join_timeout_seconds",
                        12.0,
                    )
                )
            except Exception:
                pass
            producer.join(timeout=join_timeout)
            producer.close()
