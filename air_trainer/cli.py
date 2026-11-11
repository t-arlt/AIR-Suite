"""Headless console interface for Linux, Windows and SSH sessions."""

from __future__ import annotations

import argparse
import copy
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

from air_trainer.config.manager import load_configuration
from air_trainer.constants import (
    DATA_MODE_EXISTING,
    DATA_MODE_EXISTING_GENERATE,
    DATA_MODE_GENERATE,
    EXISTING_DATA_MODES,
    GENERATION_DATA_MODES,
    TASK_DENOISING,
    TASK_MOTION,
    TASK_RING,
)
from air_trainer.core.paths import (
    default_parameter_file,
    plugin_root,
    project_root,
)
from air_trainer.core.plugin_registry import (
    PluginRecord,
    discover_all_plugins,
    generator_default_parameters,
    loss_default_parameters,
)
from air_trainer.core.system_metrics import available_gpu_descriptions
from air_trainer.training.controller import training_controller_process_entry
from air_trainer.version import APP_CREDIT, APP_NAME, APP_VERSION


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the parser without importing Tkinter or PyTorch."""
    parser = argparse.ArgumentParser(
        prog="run_trainer.py",
        description=(
            f"{APP_NAME} v{APP_VERSION} - headless training for SSH and "
            "non-graphical systems"
        ),
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Start without the graphical user interface.",
    )
    parser.add_argument(
        "--list-plugins",
        action="store_true",
        help="List detected generator, CNN and loss plug-ins and exit.",
    )
    parser.add_argument(
        "--task",
        choices=(TASK_DENOISING, TASK_MOTION, TASK_RING),
        default=TASK_DENOISING,
        help="Training task.",
    )
    parser.add_argument(
        "--data-mode",
        choices=(
            DATA_MODE_EXISTING,
            DATA_MODE_EXISTING_GENERATE,
            DATA_MODE_GENERATE,
        ),
        default=DATA_MODE_GENERATE,
        help=(
            "Use existing data, combine existing and generated data, or "
            "generate a completely new dataset."
        ),
    )
    parser.add_argument(
        "--work-root",
        default=os.path.join(project_root(), "training_runs"),
        help="Output root for checkpoints, logs and generated datasets.",
    )
    parser.add_argument(
        "--dataset-root",
        default="",
        help="Existing dataset containing IMAGES and GT folders.",
    )
    parser.add_argument(
        "--real-data-root",
        default="",
        help=(
            "Optional TIFF folder used for indexed real-data previews; "
            "ground truth is not required."
        ),
    )
    parser.add_argument(
        "--parameter-file",
        default=default_parameter_file(),
        help="JSON parameter file.",
    )
    parser.add_argument(
        "--generator",
        default="",
        help="Generator plug-in name; the first compatible plug-in is used.",
    )
    parser.add_argument(
        "--loss",
        "--losses",
        dest="losses",
        default="",
        help=(
            "Comma-separated loss plug-in names, or 'all'. The configured "
            "task default is used when omitted."
        ),
    )
    parser.add_argument(
        "--networks",
        default="all",
        help="Comma-separated CNN plug-in names, or 'all'.",
    )
    parser.add_argument(
        "--gpus",
        default="all",
        help="Physical GPU IDs, for example '0,1'; use 'all' or 'cpu'.",
    )
<<<<<<< HEAD
=======
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument(
        "--manual", action="store_true",
        help="Disable scientific autonomous adaptation."
    )
    strategy.add_argument(
        "--autonomous", action="store_true",
        help="Enable scientific autonomous adaptation."
    )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Maximum training rounds; 0 means unlimited.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Save validation previews in headless mode.",
    )
    parser.add_argument(
        "--plugin-root",
        action="append",
        default=[],
        help=(
            "Additional directory searched recursively for gen_*.py, "
            "net_*.py and loss_*.py."
        ),
    )
    return parser


def _discover(extra_roots: Sequence[str]) -> Tuple[
    List[PluginRecord],
    List[PluginRecord],
    List[PluginRecord],
    List[str],
]:
    roots = [project_root(), plugin_root(), *extra_roots]
    return discover_all_plugins(roots)


def _print_plugin_group(
    title: str,
    records: Sequence[PluginRecord],
) -> None:
    print(f"\n{title}:")
    for record in records:
        tasks = ", ".join(record.tasks)
        print(
            f"  {record.name:<34} v{record.version:<8} "
            f"[{tasks}]  {record.path}"
        )


def _print_plugins(
    generators: Sequence[PluginRecord],
    networks: Sequence[PluginRecord],
    losses: Sequence[PluginRecord],
    errors: Sequence[str],
) -> None:
    print(f"{APP_NAME} v{APP_VERSION} - {APP_CREDIT}")
    _print_plugin_group("Generators", generators)
    _print_plugin_group("CNNs", networks)
    _print_plugin_group("Loss functions", losses)
    if errors:
        print("\nPlug-in warnings:", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)


def _select_single_plugin(
    records: Sequence[PluginRecord],
    task: str,
    requested: str,
    kind: str,
    configured_default: str = "",
) -> PluginRecord:
    compatible = [record for record in records if record.supports(task)]
    if not compatible:
        raise RuntimeError(f"No {kind} plug-in supports task '{task}'.")
    selection = requested.strip() or configured_default.strip()
    if not selection:
        return compatible[0]
    for record in compatible:
        if selection in {record.name, record.display_name, record.path}:
            return record
    available = ", ".join(record.name for record in compatible)
    raise RuntimeError(
        f"{kind.title()} plug-in '{selection}' was not found. "
        f"Available: {available}"
    )




def _select_losses(
    records: Sequence[PluginRecord],
    task: str,
    requested: str,
    configured_default: str,
) -> List[PluginRecord]:
    """Select one or more task-compatible loss plug-ins."""
    compatible = [record for record in records if record.supports(task)]
    if not compatible:
        raise RuntimeError(f"No loss plug-in supports task '{task}'.")
    normalized = requested.strip()
    if not normalized:
        normalized = configured_default.strip()
    if not normalized:
        return [compatible[0]]
    if normalized.lower() == "all":
        return compatible
    names = {
        value.strip()
        for value in normalized.split(",")
        if value.strip()
    }
    selected = [
        record
        for record in compatible
        if record.name in names
        or record.display_name in names
        or record.path in names
    ]
    matched = {record.name for record in selected}
    missing = sorted(
        value
        for value in names
        if value not in matched
        and not any(
            value in {record.display_name, record.path}
            for record in selected
        )
    )
    if missing:
        available = ", ".join(record.name for record in compatible)
        raise RuntimeError(
            f"Loss plug-in(s) not found: {', '.join(missing)}. "
            f"Available: {available}"
        )
    if not selected:
        raise RuntimeError("At least one loss function must be selected.")
    return selected


def _select_networks(
    records: Sequence[PluginRecord],
    task: str,
    requested: str,
) -> List[PluginRecord]:
    compatible = [record for record in records if record.supports(task)]
    if requested.strip().lower() == "all":
        if not compatible:
            raise RuntimeError(f"No CNN supports task '{task}'.")
        return compatible
    names = {
        value.strip()
        for value in requested.split(",")
        if value.strip()
    }
    selected = [record for record in compatible if record.name in names]
    missing = sorted(names - {record.name for record in selected})
    if missing:
        available = ", ".join(record.name for record in compatible)
        raise RuntimeError(
            f"CNN plug-in(s) not found: {', '.join(missing)}. "
            f"Available: {available}"
        )
    if not selected:
        raise RuntimeError("At least one CNN must be selected.")
    return selected


def _parse_gpu_ids(value: str) -> List[int]:
    normalized = value.strip().lower()
    if normalized in {"", "cpu", "none", "off"}:
        return []
    available = {index for index, _name in available_gpu_descriptions()}
    if normalized == "all":
        return sorted(available)
    try:
        selected = sorted(
            {
                int(item.strip())
                for item in value.split(",")
                if item.strip()
            }
        )
    except ValueError as exc:
        raise RuntimeError(
            "--gpus expects 'all', 'cpu', or IDs such as 0,1."
        ) from exc
    invalid = [index for index in selected if index not in available]
    if invalid:
        raise RuntimeError(
            "Unavailable physical GPU ID(s): "
            + ", ".join(str(index) for index in invalid)
        )
    return selected


def _ensure_plugin_parameters(
    configuration: Dict[str, Any],
    generators: Sequence[PluginRecord],
    losses: Sequence[PluginRecord],
) -> None:
    generator_root = configuration.setdefault("generator", {}).setdefault(
        "parameters",
        {},
    )
    for record in generators:
        try:
            defaults = generator_default_parameters(record)
        except Exception:
            defaults = {}
        current = generator_root.get(record.name)
        if not isinstance(current, dict):
            generator_root[record.name] = copy.deepcopy(defaults)
            continue
        for key, value in defaults.items():
            current.setdefault(key, copy.deepcopy(value))

    loss_root = configuration.setdefault("loss", {}).setdefault(
        "parameters",
        {},
    )
    for record in losses:
        try:
            defaults = loss_default_parameters(record)
        except Exception:
            defaults = {}
        current = loss_root.get(record.name)
        if not isinstance(current, dict):
            loss_root[record.name] = copy.deepcopy(defaults)
            continue
        for key, value in defaults.items():
            current.setdefault(key, copy.deepcopy(value))


def _format_console_message(message_type: str, payload: Any) -> Optional[str]:
    stamp = datetime.now().strftime("%H:%M:%S")
    if message_type == "log":
        return f"[{stamp}] {payload}"
    if message_type == "status":
        return f"[{stamp}] STATUS: {payload}"
    if message_type == "info" and isinstance(payload, dict):
        return (
            f"[{stamp}] Round {payload.get('cycle', '–')} | "
            f"{payload.get('training', '')} | "
            f"Images {payload.get('dataset_count', '–')} | "
            f"CNN {payload.get('current_model', '–')}"
        )
    if message_type == "model_update" and isinstance(payload, dict):
        loss_name = payload.get("loss_display_name", payload.get("loss", ""))
        return (
            f"[{stamp}] {payload.get('display_name', payload.get('network'))}: "
            f"epoch {payload.get('epoch', '–')}, "
            f"loss={loss_name}, "
            f"val={_number(payload.get('validation_loss'), 6)}, "
            f"PSNR={_number(payload.get('psnr'), 3)}, "
            f"SSIM={_number(payload.get('ssim'), 4)}, "
            f"batch/GPU={payload.get('batch_per_gpu', '–')}"
        )
    if message_type == "strategy_update" and isinstance(payload, dict):
        history = payload.get("history", [])
        if isinstance(history, list) and history:
            latest = history[-1]
            return (
                f"[{stamp}] ADAPTIVE: patch={latest.get('patch_size', '–')}, "
                f"difficulty={_number(latest.get('difficulty'), 3)}, "
                f"series={latest.get('new_series', '–')}, "
                f"epochs={latest.get('epochs', '–')}"
            )
        return None
    if message_type == "preview":
        return f"[{stamp}] Preview: {payload}"
    if message_type == "error":
        return f"[{stamp}] ERROR:\n{payload}"
    return None


def _number(value: Any, digits: int) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "–"


def _drain_messages(source: Any, reason: str) -> str:
    while True:
        try:
            message_type, payload = source.get_nowait()
        except queue.Empty:
            break
        except Exception:
            break
        if message_type == "process_exit" and isinstance(payload, dict):
            reason = str(payload.get("reason", reason))
            continue
        text = _format_console_message(message_type, payload)
        if text:
            target = sys.stderr if message_type == "error" else sys.stdout
            print(text, file=target, flush=True)
    return reason


def run_headless(arguments: argparse.Namespace) -> int:
    """Run the controller in a spawned process and stream messages."""
    generators, networks, losses, errors = _discover(arguments.plugin_root)
    for error in errors:
        print(f"Plug-in warning: {error}", file=sys.stderr)
    if arguments.list_plugins:
        _print_plugins(generators, networks, losses, errors)
        return 0

    configuration = load_configuration(os.path.abspath(arguments.parameter_file))
    _ensure_plugin_parameters(configuration, generators, losses)
<<<<<<< HEAD
=======
    if arguments.manual:
        configuration["adaptive"]["enabled"] = False
    if arguments.autonomous:
        configuration["adaptive"]["enabled"] = True
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    if arguments.rounds is not None:
        configuration["application"]["max_training_rounds"] = max(
            0,
            int(arguments.rounds),
        )
    configuration["preview"]["save_validation_preview"] = bool(
        arguments.preview
    )
    generator: Optional[PluginRecord] = None
    if arguments.data_mode in GENERATION_DATA_MODES:
        generator = _select_single_plugin(
            generators,
            arguments.task,
            arguments.generator,
            "generator",
        )
    default_loss = str(
        configuration.get("loss", {})
        .get("default_by_task", {})
        .get(arguments.task, "")
    )
    selected_losses = _select_losses(
        losses,
        arguments.task,
        arguments.losses,
        configured_default=default_loss,
    )
    selected_networks = _select_networks(
        networks,
        arguments.task,
        arguments.networks,
    )
    if arguments.data_mode in EXISTING_DATA_MODES:
        if not arguments.dataset_root:
            raise RuntimeError(
                "--dataset-root is required when existing training data "
                "are enabled."
            )
        if not os.path.isdir(arguments.dataset_root):
            raise RuntimeError(
                f"Dataset directory does not exist: {arguments.dataset_root}"
            )
    if arguments.real_data_root and not os.path.isdir(
        arguments.real_data_root
    ):
        raise RuntimeError(
            f"Real-data directory does not exist: {arguments.real_data_root}"
        )
    gpu_ids = _parse_gpu_ids(arguments.gpus)
    options = {
<<<<<<< HEAD
=======
        "initialize_training_controls": True,
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        "task": arguments.task,
        "data_mode": arguments.data_mode,
        "work_root": os.path.abspath(arguments.work_root),
        "existing_dataset_root": os.path.abspath(arguments.dataset_root)
        if arguments.dataset_root
        else "",
        "real_data_root": os.path.abspath(arguments.real_data_root)
        if arguments.real_data_root
        else "",
        "generator": generator.to_dict() if generator else None,
        "losses": [record.to_dict() for record in selected_losses],
        "networks": [record.to_dict() for record in selected_networks],
        "configuration": configuration,
    }
    os.makedirs(options["work_root"], exist_ok=True)
    print(
        f"{APP_NAME} v{APP_VERSION} · {APP_CREDIT}\n"
        f"task={arguments.task}, data_mode={arguments.data_mode}, "
        f"losses={','.join(item.name for item in selected_losses)}, "
        f"GPUs={gpu_ids or 'CPU'}",
        flush=True,
    )
    context = mp.get_context("spawn")
    stop_event = context.Event()
    message_queue = context.Queue()
    control_queue = context.Queue()
    process = context.Process(
        target=training_controller_process_entry,
        args=(
            os.path.abspath(arguments.parameter_file),
            options,
            gpu_ids,
            stop_event,
            message_queue,
            control_queue,
        ),
        name="restoration-headless-controller",
    )

    interrupted = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal interrupted
        interrupted = True
        stop_event.set()
        print("\nControlled stop requested ...", flush=True)

    previous_sigint = signal.signal(signal.SIGINT, request_stop)
    previous_sigterm = None
    if hasattr(signal, "SIGTERM"):
        previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    reason = "stopped"
    exit_code: Optional[int] = None
    try:
        process.start()
        while process.is_alive():
            reason = _drain_messages(message_queue, reason)
            time.sleep(0.10)
        process.join(timeout=10.0)
        reason = _drain_messages(message_queue, reason)
        exit_code = process.exitcode
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)
        if process.is_alive():
            stop_event.set()
            process.join(timeout=15.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5.0)
        try:
            message_queue.cancel_join_thread()
            message_queue.close()
        except Exception:
            pass
        try:
            control_queue.cancel_join_thread()
            control_queue.close()
        except Exception:
            pass
        try:
            process.close()
        except Exception:
            pass
    if interrupted:
        return 130
    if reason == "error" or exit_code not in (0, None):
        return 1
    return 0
