"""CPU integration test for CNN/loss Cartesian-product benchmarking."""

from __future__ import annotations

import copy
import csv
import os
import queue
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _drain(source: "queue.Queue[Tuple[str, Any]]") -> List[Tuple[str, Any]]:
    result: List[Tuple[str, Any]] = []
    while True:
        try:
            result.append(source.get_nowait())
        except queue.Empty:
            return result


def main() -> None:
    from air_trainer.config.manager import load_configuration
    from air_trainer.constants import DATA_MODE_EXISTING, TASK_DENOISING
    from air_trainer.core.paths import (
        build_dataset_paths,
        build_output_paths,
        default_parameter_file,
    )
    from air_trainer.core.plugin_registry import (
        discover_all_plugins,
        generator_default_parameters,
        import_plugin_module,
    )
    from air_trainer.training.controller import (
        training_controller_process_entry,
    )

    root = tempfile.mkdtemp(prefix="air_multi_loss_")
    try:
        generators, networks, losses, errors = discover_all_plugins(
            [PROJECT_ROOT]
        )
        if errors:
            raise RuntimeError("\n".join(errors))
        generator_record = next(
            item for item in generators if item.name == "noise_denoising"
        )
        network = next(item for item in networks if item.name == "unet")
        selected_losses = [
            next(item for item in losses if item.name == name)
            for name in ("generic_l1", "generic_charbonnier")
        ]
        generator_module = import_plugin_module(
            generator_record.path,
            "multi_loss_dataset_generator",
        )
        parameters = generator_default_parameters(generator_record)
        parameters.update(
            {
                "height": 32,
                "width": 32,
                "images_per_series_min": 4,
                "images_per_series_max": 4,
                "output_dtypes": ["uint8"],
            }
        )
        dataset_root = os.path.join(root, "dataset")
        dataset_paths = build_dataset_paths(dataset_root)
        for path in dataset_paths.values():
            os.makedirs(path, exist_ok=True)
        generator_module.Generator(parameters).generate_series(
            dataset_paths,
            0,
            1,
            {},
            type("Stop", (), {"is_set": lambda self: False})(),
            lambda _message: None,
        )

        configuration = copy.deepcopy(
            load_configuration(default_parameter_file())
        )
        configuration["application"]["continuous_training"] = False
        configuration["application"]["max_training_rounds"] = 1
        configuration["hardware"]["device_mode"] = "cpu"
        configuration["hardware"]["auto_batch"]["enabled"] = False
        configuration["hardware"]["batch_per_gpu"] = 1
        configuration["hardware"]["num_workers"] = 0
        configuration["hardware"]["num_workers_windows"] = 0
        configuration["training"]["base_channels"] = 2
        configuration["training"]["patch_size"] = 32
        configuration["training"]["epochs_per_round"] = 1
        configuration["training"]["train_immediately_on_resume"] = True
        configuration["adaptive"]["enabled"] = False
        configuration["adaptive"]["network_tournament"]["mode"] = "all"
        configuration["preview"]["save_validation_preview"] = False
        work_root = os.path.join(root, "output")
        options: Dict[str, Any] = {
            "task": TASK_DENOISING,
            "data_mode": DATA_MODE_EXISTING,
            "work_root": work_root,
            "existing_dataset_root": dataset_root,
            "real_data_root": "",
            "generator": None,
            "losses": [item.to_dict() for item in selected_losses],
            "networks": [network.to_dict()],
            "configuration": configuration,
        }
        messages: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        controls: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        training_controller_process_entry(
            default_parameter_file(),
            options,
            [],
            threading.Event(),
            messages,
            controls,
        )
        captured = _drain(messages)
        errors = [payload for kind, payload in captured if kind == "error"]
        if errors:
            raise RuntimeError(f"Controller errors: {errors}")
        rows = [payload for kind, payload in captured if kind == "model_rows"]
        if not rows:
            raise RuntimeError("No model ranking was emitted.")
        final_rows = rows[-1]
        candidate_ids = {
            str(row.get("candidate_id", "")) for row in final_rows
        }
        if len(candidate_ids) != 2:
            raise RuntimeError(
                f"Expected two CNN/loss candidates, got {candidate_ids}."
            )
        sample_counts = {
            int(row.get("samples_seen_total", -1)) for row in final_rows
        }
        if len(sample_counts) != 1:
            raise RuntimeError(
                f"Candidate sample counts are not equal: {sample_counts}."
            )
        output_paths = build_output_paths(work_root, TASK_DENOISING)
        checkpoint_dirs = [
            item
            for item in Path(output_paths["checkpoints"]).iterdir()
            if item.is_dir() and "__" in item.name
        ]
        if len(checkpoint_dirs) != 2:
            raise RuntimeError("Independent candidate checkpoints are missing.")
        overview = os.path.join(
            output_paths["logs"],
            "training_overview.csv",
        )
        with open(overview, newline="", encoding="utf-8") as handle:
            csv_rows = list(csv.DictReader(handle))
        if len(csv_rows) != 2:
            raise RuntimeError(
                f"Expected two detailed CSV rows, got {len(csv_rows)}."
            )
        required_fields = {
            "data_loading_time",
            "cpu_transform_time",
            "h2d_transfer_time",
            "forward_time",
            "backward_time",
            "optimizer_time",
            "validation_time",
            "idle_wait_time",
            "gpu_utilization_mean",
            "vram_used_mean_percent",
            "vram_used_peak_percent",
            "cpu_utilization_mean",
            "ram_utilization_mean",
            "data_loader_queue_depth_mean",
            "producer_queue_depth_mean",
            "train_time",
            "samples_seen_total",
            "batch_adjustment_reason",
        }
        missing = required_fields.difference(csv_rows[0])
        if missing:
            raise RuntimeError(
                f"Detailed performance CSV fields are missing: {missing}."
            )
        print("Multi-loss fair-training integration test passed.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
