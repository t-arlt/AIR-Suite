"""Focused regression checks for version-06 preview and motion features."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> None:
    from air_trainer.config.manager import load_configuration
    from air_trainer.core.paths import (
        build_dataset_paths,
        default_parameter_file,
    )
    from air_trainer.core.plugin_registry import (
        discover_all_plugins,
        import_plugin_module,
    )
    from air_trainer.training.preview import (
        next_preview_path,
        save_restoration_preview,
    )

    configuration = load_configuration(default_parameter_file())
<<<<<<< HEAD
    if configuration["application"]["version"] != "1.3.0":
        raise RuntimeError("Version 1.3.0 configuration was not loaded.")
=======
    from air_core.version import SUITE_VERSION

    if configuration["application"]["version"] != SUITE_VERSION:
        raise RuntimeError("Unexpected release version in configuration.")
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)

    temporary = tempfile.mkdtemp(prefix="air_trainer_v06_features_")
    try:
        preview_dir = os.path.join(temporary, "previews")
        input_image = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32)
        input_image = input_image.reshape(64, 64)
        restored = np.clip(input_image * 0.95 + 0.02, 0.0, 1.0)
        confidence = np.ones_like(input_image, dtype=np.float32) * 0.75
        first = next_preview_path(
            preview_dir,
            "validation",
            "unet",
            1,
            "sample",
        )
        save_restoration_preview(
            first,
            input_image,
            input_image,
            restored,
            confidence,
            "denoising",
            configuration,
            "sample",
        )
        second = next_preview_path(
            preview_dir,
            "real",
            "unet",
            2,
            "real.tif",
        )
        if not os.path.basename(first).startswith("preview_000001_"):
            raise RuntimeError(f"Unexpected first preview name: {first}")
        if not os.path.basename(second).startswith("preview_000002_"):
            raise RuntimeError(f"Unexpected second preview name: {second}")

        generators, _networks, _losses, errors = discover_all_plugins(
            [PROJECT_ROOT]
        )
        if errors:
            raise RuntimeError("\n".join(errors))
        record = next(
            item for item in generators if item.name == "motion_artifact_ct"
        )
        module = import_plugin_module(record.path, "v06_motion_feature")
        parameters = module.get_default_parameters()
        parameters.update(
            {
                "nx": 32,
                "ny": 32,
                "nt": 3,
                "n_angles": 24,
                "detector_count": 16,
                "base_radii_min": 0.32,
                "base_radii_max": 0.38,
                "base_radii_spread": 0.01,
                "minimum_slice_pixels": 1,
                "poisson_noise": False,
                "vibration_enabled": True,
                "vibration_max_pixels": 3.0,
                "vibration_frequency_min": 1.0,
                "vibration_frequency_max": 2.0,
            }
        )
        generator = module.Generator(parameters)
        sampled = generator._sample_parameters({"difficulty": 1.0})
        vibration = np.asarray(
            sampled["vibration_pixels"],
            dtype=np.float64,
        )
        if vibration.shape != (3,):
            raise RuntimeError("Motion vibration must have X/Y/Z components.")
        if np.any(vibration < 0.0) or np.any(vibration > 3.0):
            raise RuntimeError(f"Vibration outside 0..3 pixels: {vibration}")

        paths = build_dataset_paths(os.path.join(temporary, "motion_dataset"))
        for path in paths.values():
            os.makedirs(path, exist_ok=True)
        saved = generator.generate_series(
            paths,
            0,
            1,
            {"difficulty": 1.0},
            type("Stop", (), {"is_set": lambda self: False})(),
            lambda _message: None,
        )
        if saved <= 0:
            raise RuntimeError("Motion generator saved no training slices.")
        json_files = sorted(
            name for name in os.listdir(paths["json"]) if name.endswith(".json")
        )
        with open(
            os.path.join(paths["json"], json_files[0]),
            "r",
            encoding="utf-8",
        ) as handle:
            metadata = json.load(handle)
        values = metadata.get("vibration_pixels")
        if not isinstance(values, list) or len(values) != 3:
            raise RuntimeError("Vibration metadata is incomplete.")
        if any(float(value) > 3.0 for value in values):
            raise RuntimeError("Stored vibration exceeds three pixels.")
        print("Version-06 feature test passed.")
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()
