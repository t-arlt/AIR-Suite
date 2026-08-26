"""Fast tests for the version-06 closed-loop strategy."""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass

import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
from PIL import Image

from air_trainer.config.defaults import default_configuration
from air_trainer.core.paths import build_dataset_paths
from air_trainer.training.adaptive_strategy import (
    load_adaptive_state,
    network_hyperparameters,
    plan_training_round,
    prune_generated_dataset,
    select_base_channels,
    select_networks_for_round,
    update_after_round,
)


@dataclass(frozen=True)
class DummyNetwork:
    """Minimal object matching the controller's network-name contract."""

    name: str


def _build_generated_dataset(root: str) -> dict:
    paths = build_dataset_paths(os.path.join(root, "dataset"))
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
    for sample_index in range(5):
        for image_index in range(3):
            identifier = (
                f"test_sample_{sample_index:05d}_img{image_index:04d}"
            )
            array = np.zeros((16, 16), dtype=np.uint8)
            Image.fromarray(array).save(
                os.path.join(paths["gt"], f"{identifier}_GT.tif")
            )
            Image.fromarray(array).save(
                os.path.join(paths["images"], f"{identifier}.tif")
            )
    return paths


def main() -> None:
    configuration = default_configuration()
    root = tempfile.mkdtemp(prefix="air_adaptive_test_")
    try:
        output_paths = {
            "logs": os.path.join(root, "logs"),
            "checkpoints": os.path.join(root, "checkpoints"),
        }
        os.makedirs(output_paths["logs"], exist_ok=True)
        os.makedirs(output_paths["checkpoints"], exist_ok=True)
        state = load_adaptive_state(
            output_paths,
            "denoising",
            configuration,
        )
        selected = select_base_channels(configuration, [], state)
        if selected != configuration["training"]["base_channels"]:
            raise RuntimeError("CPU must use the configured network width.")
        plan = plan_training_round(configuration, state, 100, True)
        if plan["patch_size"] != 128 or plan["new_series"] <= 0:
            raise RuntimeError(f"Unexpected adaptive plan: {plan}")
        initial = network_hyperparameters(
            state,
            "unet",
            "denoising",
            configuration,
        )
        results = {
            "unet": {
                "validation_loss": 1.0,
                "batch_per_gpu": 2,
                "peak_vram_percent": 50.0,
                "hyperparameters": initial,
            },
            "residual_unet": {
                "validation_loss": 0.8,
                "batch_per_gpu": 2,
                "peak_vram_percent": 92.0,
                "hyperparameters": initial,
            },
        }
        update_after_round(
            state,
            configuration,
            "denoising",
            1,
            {**plan, "round": 1},
            100,
            results,
        )
        if not state["history"]:
            raise RuntimeError("Adaptive history was not stored.")
        state["network_states"]["attention_unet"] = {
            "last_validation": 0.9,
            "hyperparameters": initial,
        }
        networks = [
            DummyNetwork("unet"),
            DummyNetwork("residual_unet"),
            DummyNetwork("attention_unet"),
            DummyNetwork("unet_aspp"),
        ]
        state["network_states"]["unet_aspp"] = {
            "last_validation": 1.2,
            "hyperparameters": initial,
        }
        configuration["adaptive"]["network_tournament"][
            "mode"
        ] = "top_k"
        selected_networks = select_networks_for_round(
            networks,
            state,
            configuration,
            3,
        )
        if len(selected_networks) != 3:
            raise RuntimeError("Top-K network selection failed.")

        dataset_paths = _build_generated_dataset(root)
        configuration["adaptive"]["replay"][
            "maximum_generated_images"
        ] = 7
        configuration["adaptive"]["replay"]["recent_rounds"] = 0
        removed = prune_generated_dataset(
            dataset_paths,
            output_paths,
            configuration,
            10,
            lambda _message: None,
        )
        remaining = len(os.listdir(dataset_paths["images"]))
        if removed <= 0 or remaining > 7:
            raise RuntimeError("Synthetic dataset pruning failed.")
        print("Adaptive strategy test passed.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
