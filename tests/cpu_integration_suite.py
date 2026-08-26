"""Deterministic CPU integration suite for all AIR data modes."""

from __future__ import annotations

import copy
import os
import queue
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _drain(messages: "queue.Queue[Tuple[str, Any]]") -> List[Tuple[str, Any]]:
    captured: List[Tuple[str, Any]] = []
    while True:
        try:
            captured.append(messages.get_nowait())
        except queue.Empty:
            return captured


def _base_configuration() -> Dict[str, Any]:
    from air_trainer.config.manager import load_configuration
    from air_trainer.core.paths import default_parameter_file

    configuration = copy.deepcopy(load_configuration(default_parameter_file()))
    configuration["application"]["continuous_training"] = False
    configuration["application"]["max_training_rounds"] = 1
    configuration["hardware"]["device_mode"] = "cpu"
    configuration["adaptive"]["enabled"] = False
    configuration["hardware"]["auto_batch"]["enabled"] = False
    configuration["hardware"]["batch_per_gpu"] = 1
    configuration["hardware"]["num_workers"] = 0
    configuration["hardware"]["num_workers_windows"] = 0
    configuration["generator"]["num_workers_gen"] = 2
    configuration["generator"]["queue_size"] = 2
    configuration["training"]["base_channels"] = 2
    configuration["training"]["patch_size"] = 32
    configuration["training"]["epochs_per_round"] = 1
    configuration["training"]["new_series_per_round"] = 1
    configuration["preview"]["save_validation_preview"] = True
    configuration["preview"]["real_tile_size"] = 32
    configuration["preview"]["real_overlap"] = 8
    return configuration


def _run_controller(
    parameter_path: str,
    options: Dict[str, Any],
) -> List[Tuple[str, Any]]:
    from air_trainer.training.controller import (
        training_controller_process_entry,
    )

    stop_event = threading.Event()
    messages: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
    controls: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    training_controller_process_entry(
        parameter_path,
        options,
        [],
        stop_event,
        messages,
        controls,
    )
    captured = _drain(messages)
    errors = [payload for kind, payload in captured if kind == "error"]
    if errors:
        raise RuntimeError(f"Controller errors: {errors}")
    if not any(kind == "model_update" for kind, _payload in captured):
        raise RuntimeError(f"No model update received: {captured[-20:]}")
    return captured


def main() -> None:
    from air_trainer.config.manager import save_json_atomic
    from air_trainer.constants import (
        DATA_MODE_EXISTING,
        DATA_MODE_EXISTING_GENERATE,
        DATA_MODE_GENERATE,
        TASK_DENOISING,
    )
    from air_trainer.core.dataset_index import scan_training_records
    from air_trainer.core.paths import build_dataset_paths, build_output_paths
    from air_trainer.core.plugin_registry import (
        discover_all_plugins,
        generator_default_parameters,
        import_plugin_module,
    )
    from air_trainer.core.tiff_io import write_tiff_atomic

    root = tempfile.mkdtemp(prefix="air_trainer_cpu_suite_")
    try:
        generators, networks, losses, errors = discover_all_plugins([PROJECT_ROOT])
        if errors:
            raise RuntimeError("\n".join(errors))
        generator_record = next(
            item for item in generators if item.name == "noise_denoising"
        )
        network = next(item for item in networks if item.name == "unet")
        loss = next(
            item
            for item in losses
            if item.name == "generic_huber_gradient"
        )
        generator_module = import_plugin_module(
            generator_record.path,
            "cpu_suite_generator",
        )
        generator_parameters = generator_default_parameters(generator_record)
        generator_parameters.update(
            {
                "height": 32,
                "width": 32,
                "images_per_series_min": 2,
                "images_per_series_max": 2,
                "output_dtypes": ["uint8"],
            }
        )

        existing_root = os.path.join(root, "existing")
        existing_paths = build_dataset_paths(existing_root)
        for path in existing_paths.values():
            os.makedirs(path, exist_ok=True)
        generator_module.Generator(generator_parameters).generate_series(
            existing_paths,
            0,
            1,
            {},
            type("Stop", (), {"is_set": lambda self: False})(),
            lambda _message: None,
        )
        existing_count = len(scan_training_records(existing_paths))
        if existing_count != 2:
            raise RuntimeError("Existing dataset setup failed.")

        real_root = os.path.join(root, "real")
        os.makedirs(real_root, exist_ok=True)
        y_axis, x_axis = np.mgrid[0:35, 0:41]
        real_image = 5000.0 + 45000.0 * x_axis / max(1, x_axis.max())
        real_image += 6000.0 * np.sin(y_axis / 8.0)
        write_tiff_atomic(
            os.path.join(real_root, "real_16bit.tif"),
            np.clip(real_image, 0, 65535).astype(np.uint16),
        )

        modes = (
            (DATA_MODE_EXISTING, False, False),
            (DATA_MODE_GENERATE, True, False),
            (DATA_MODE_EXISTING_GENERATE, True, True),
        )
        for index, (mode, generate, use_real) in enumerate(modes, start=1):
            configuration = _base_configuration()
            configuration["training"]["train_immediately_on_resume"] = (
                not generate
            )
            configuration["generator"]["parameters"][
                "noise_denoising"
            ].update(generator_parameters)
            parameter_path = os.path.join(root, f"parameters_{index}.json")
            save_json_atomic(parameter_path, configuration)
            work_root = os.path.join(root, f"output_{index}")
            options = {
                "task": TASK_DENOISING,
                "data_mode": mode,
                "work_root": work_root,
                "existing_dataset_root": (
                    existing_root if mode != DATA_MODE_GENERATE else ""
                ),
                "real_data_root": real_root if use_real else "",
                "generator": (
                    generator_record.to_dict() if generate else None
                ),
                "losses": [loss.to_dict()],
                "networks": [network.to_dict()],
                "configuration": configuration,
            }
            captured = _run_controller(parameter_path, options)
            output_paths = build_output_paths(work_root, TASK_DENOISING)
            csv_path = os.path.join(
                output_paths["logs"],
                "training_overview.csv",
            )
            if not os.path.isfile(csv_path):
                raise RuntimeError(f"CSV missing for data mode {mode}.")
            checkpoint_candidates = list(
                Path(output_paths["checkpoints"]).rglob("best_model.pt")
            )
            if not checkpoint_candidates:
                raise RuntimeError(f"Checkpoint missing for data mode {mode}.")
            import torch

            try:
                checkpoint = torch.load(
                    checkpoint_candidates[0],
                    map_location="cpu",
                    weights_only=False,
                )
            except TypeError:
                checkpoint = torch.load(
                    checkpoint_candidates[0],
                    map_location="cpu",
                )
            normalization = checkpoint.get("normalization_policy", {})
            if normalization.get("source") != "trainer_training":
                raise RuntimeError(
                    "Checkpoint did not preserve training normalization."
                )
            manifest_path = Path(
                f"{checkpoint_candidates[0]}.manifest.json"
            )
            if not manifest_path.is_file():
                raise RuntimeError("Checkpoint provenance manifest missing.")
            if index == 1:
                from air_inference.model_registry import scan_models

                model_records, scan_errors = scan_models(
                    output_paths["checkpoints"],
                    selection_profile="microstructure",
                )
                if scan_errors or not model_records:
                    raise RuntimeError(
                        f"Trainer-to-Inference scan failed: {scan_errors}"
                    )
                if model_records[0].compatibility_status != "exact":
                    raise RuntimeError(
                        "Fresh Trainer checkpoint was not exactly compatible."
                    )
                if (
                    model_records[0].normalization_policy.get("source")
                    != "trainer_training"
                ):
                    raise RuntimeError(
                        "Inference did not reuse training normalization."
                    )
            previews = [
                str(payload)
                for kind, payload in captured
                if kind == "preview"
            ]
            if not previews or not os.path.isfile(previews[-1]):
                raise RuntimeError(f"Preview missing for data mode {mode}.")
            if use_real and "_real_" not in os.path.basename(previews[-1]):
                raise RuntimeError("Real-data preview was not selected.")
            if generate:
                generated_paths = build_dataset_paths(output_paths["dataset"])
                if not scan_training_records(generated_paths):
                    raise RuntimeError(f"No generated data for mode {mode}.")
            if len(scan_training_records(existing_paths)) != existing_count:
                raise RuntimeError("Existing data was modified by the trainer.")
        print("Consolidated CPU integration suite passed.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
