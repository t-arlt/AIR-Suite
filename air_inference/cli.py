"""Command-line interface using the same AIR Inference engine as the GUI."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from air_core.selection import list_selection_profiles
from air_inference.api import (
    InferenceConfig,
    InferenceEngine,
    ModelSelectionConfig,
)
from air_inference.config.manager import deep_merge
from air_inference.config.paths import default_parameter_file
from air_inference.model_registry import ModelRecord
from air_core.system_metrics import available_gpu_descriptions


def _gpu_ids(value: str) -> List[int]:
    normalized = value.strip().lower()
    if normalized in {"", "all", "auto"}:
        return [index for index, _name in available_gpu_descriptions()]
    if normalized in {"cpu", "none", "off"}:
        return []
    try:
        return sorted(
            {int(item.strip()) for item in value.split(",") if item.strip()}
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "GPUs must be 'all', 'cpu' or a comma-separated ID list."
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    """Create the English command-line parser."""
    parser = argparse.ArgumentParser(
        prog="AIR Inference Studio & Batch Processor",
        description=(
            "Select AIR Trainer checkpoints and restore TIFF folders "
            "recursively on CPU, one GPU or multiple GPUs."
        ),
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the graphical user interface.",
    )
    parser.add_argument(
        "--config",
        dest="run_config",
        help=(
            "Complete reproducible inference-run JSON file. CLI options "
            "override values from this file."
        ),
    )
    parser.add_argument("--input", help="Folder containing TIFF images.")
    parser.add_argument(
        "--output",
        help=(
            "Result folder. If omitted, a task-prefixed folder is created "
            "under INPUT/AIR_results."
        ),
    )
    parser.add_argument(
        "--model-root",
        help="Trainer work/checkpoint folder scanned recursively for models.",
    )
    parser.add_argument(
        "--checkpoint",
        help="Explicit .pt checkpoint. Overrides automatic model selection.",
    )
    parser.add_argument(
        "--task",
        choices=["denoising", "motion_artifact", "ring_artifact"],
        help="Task used when automatically selecting the best model.",
    )
    profiles = [profile.name for profile in list_selection_profiles()]
    parser.add_argument(
        "--selection-profile",
        choices=profiles,
        help="Transparent multi-metric model-selection profile.",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="'all', 'cpu' or physical GPU IDs such as 0,1.",
    )
    parser.add_argument(
        "--parameter-file",
        default=None,
        help="Persistent inference settings JSON file.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List ranked checkpoints below --model-root and exit.",
    )
    parser.add_argument("--tile-size", type=int)
    parser.add_argument("--overlap", type=int)
    parser.add_argument("--batch-per-gpu", type=int)
    parser.add_argument(
        "--no-auto-batch",
        action="store_true",
        help="Disable disposable-process auto-batch probing.",
    )
    parser.add_argument(
        "--non-recursive",
        action="store_true",
        help="Process only TIFFs directly inside the input folder.",
    )
    parser.add_argument(
        "--no-confidence",
        action="store_true",
        help="Do not save confidence-map TIFF files.",
    )
    parser.add_argument(
        "--no-previews",
        action="store_true",
        help="Do not save per-image PNG previews.",
    )
    return parser


def _settings_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    values: Dict[str, Any] = {
        "application": {},
        "hardware": {"auto_batch": {}},
        "inference": {},
        "model_selection": {},
    }
    if args.non_recursive:
        values["application"]["recursive"] = False
    if args.no_confidence:
        values["application"]["create_confidence_maps"] = False
    if args.no_previews:
        values["application"]["create_preview_png"] = False
    if args.tile_size is not None:
        values["inference"]["tile_size"] = max(16, args.tile_size)
    if args.overlap is not None:
        values["inference"]["overlap"] = max(0, args.overlap)
    if args.batch_per_gpu is not None:
        values["hardware"]["batch_per_gpu"] = max(1, args.batch_per_gpu)
    if args.no_auto_batch:
        values["hardware"]["auto_batch"]["enabled"] = False
    if args.selection_profile:
        values["model_selection"]["selection_profile"] = (
            args.selection_profile
        )
    return values


def _print_models(records: Sequence[ModelRecord]) -> None:
    if not records:
        print("No AIR Trainer checkpoints were found.")
        return
    header = (
        "Task",
        "Rank",
        "Score",
        "Network",
        "Val loss",
        "PSNR",
        "SSIM",
        "Epoch",
        "Compatibility",
        "Checkpoint",
    )
    print(" | ".join(header))
    print("-" * 170)
    task_rank: Dict[str, int] = {}
    for record in records:
        task_rank[record.task] = task_rank.get(record.task, 0) + 1
        validation = (
            f"{record.validation_loss:.6f}"
            if record.valid_metric
            else "n/a"
        )
        psnr = f"{record.psnr:.3f}" if record.psnr == record.psnr else "n/a"
        ssim = f"{record.ssim:.4f}" if record.ssim == record.ssim else "n/a"
        row = (
            record.task,
            str(task_rank[record.task]),
            f"{record.selection_score:.3f}",
            record.network_display_name,
            validation,
            psnr,
            ssim,
            str(record.epoch),
            record.compatibility_status,
            record.checkpoint_path,
        )
        print(" | ".join(row))


def _headless_message(message_type: str, payload: Any) -> None:
    if message_type == "started" and isinstance(payload, dict):
        print(
            f"Device: {payload.get('device', 'unknown')}",
            flush=True,
        )
    elif message_type == "progress" and isinstance(payload, dict):
        print(
            f"[{payload.get('processed', 0)}/{payload.get('total', 0)}] "
            f"{os.path.basename(str(payload.get('current_file', '')))} · "
            f"estimated end {payload.get('estimated_end', 'n/a')}",
            flush=True,
        )
    elif message_type == "failed" and isinstance(payload, dict):
        print(payload.get("error", "Inference failed."), file=sys.stderr)


def _run_config(args: argparse.Namespace) -> InferenceConfig:
    if args.run_config:
        config = InferenceConfig.from_json(args.run_config)
    else:
        config = InferenceConfig(input_root=args.input or "")
    model = config.model
    profile = args.selection_profile or model.profile
    model = ModelSelectionConfig(
        model_root=args.model_root or model.model_root,
        checkpoint=args.checkpoint or model.checkpoint,
        task=args.task or model.task,
        profile=profile,
    )
    gpu_ids = (
        tuple(_gpu_ids(args.gpus))
        if args.gpus is not None
        else config.gpu_ids
    )
    return InferenceConfig(
        input_root=args.input or config.input_root,
        output_root=args.output or config.output_root,
        gpu_ids=gpu_ids,
        model=model,
        parameter_file=(
            args.parameter_file
            or config.parameter_file
            or default_parameter_file()
        ),
        settings_overrides=deep_merge(
            config.settings_overrides,
            _settings_overrides(args),
        ),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run GUI or headless folder processing through one engine."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.headless and not args.list_models and not args.run_config:
        from air_inference.gui.app import launch_gui

        launch_gui(args.parameter_file or default_parameter_file())
        return 0
    config = _run_config(args)
    engine = InferenceEngine(
        parameter_file=config.parameter_file,
        overrides=config.settings_overrides,
        message_callback=_headless_message if args.headless else None,
    )
    if args.list_models:
        root = args.model_root or config.model.model_root
        if not root:
            parser.error("--list-models requires --model-root or --config.")
        _print_models(
            engine.scan_models(root, config.model.profile)
        )
        return 0
    if not config.input_root:
        parser.error("Headless inference requires an input_root.")
    if not config.model.checkpoint and not config.model.model_root:
        parser.error("Provide a checkpoint or model_root.")
    result = engine.run(config)
    print(f"Output: {result.output_root}")
    print(f"CSV: {result.csv_path}")
    print(f"Run manifest: {result.run_manifest_path}")
    print(f"Run ID: {result.run_id}")
    print(f"Processed: {result.processed}; skipped: {result.skipped}")
    return 0
