"""Validate the version-06 ring-artifact task, generator and losses."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _StopEvent:
    def is_set(self) -> bool:
        return False


def main() -> None:
    import tifffile
    import torch

    from air_trainer.config.defaults import default_configuration
    from air_trainer.core.paths import build_dataset_paths
    from air_trainer.core.plugin_registry import (
        discover_all_plugins,
        generator_default_parameters,
        import_plugin_module,
        loss_default_parameters,
    )

    generators, networks, losses, errors = discover_all_plugins(
        [str(PROJECT_ROOT)]
    )
    if errors:
        raise RuntimeError("\n".join(errors))
    ring = next(
        item for item in generators if item.name == "ring_artifact_ct"
    )
    if not ring.supports("ring_artifact"):
        raise RuntimeError("The ring generator does not declare its task.")
    if not all(item.supports("ring_artifact") for item in networks):
        raise RuntimeError("Not every shipped CNN supports ring correction.")
    ring_losses = [item for item in losses if item.supports("ring_artifact")]
    if len(ring_losses) < 5:
        raise RuntimeError("Too few ring-compatible losses were detected.")

    parameters = generator_default_parameters(ring)
    parameters.update(
        {
            "height": 96,
            "width": 112,
            "images_per_series_min": 2,
            "images_per_series_max": 2,
            "image_size_mode": "fixed",
            "ring_count": 10,
            "ring_width_pixels": 5.0,
            "ring_intensity_fraction": 0.30,
            "output_dtypes": ["uint8", "uint16", "float32"],
        }
    )
    module = import_plugin_module(ring.path, "ring_feature_generator")
    with tempfile.TemporaryDirectory() as temporary:
        paths = build_dataset_paths(temporary)
        for directory in paths.values():
            os.makedirs(directory, exist_ok=True)
        saved = module.Generator(parameters).generate_series(
            paths,
            0,
            1,
            {"difficulty": 0.75},
            _StopEvent(),
            lambda _message: None,
        )
        if saved != 2:
            raise RuntimeError(f"Expected 2 ring samples, received {saved}.")
        image_path = sorted(Path(paths["images"]).glob("*.tif"))[0]
        gt_path = sorted(Path(paths["gt"]).glob("*.tif"))[0]
        mask_path = sorted(Path(paths["mask"]).glob("*.tif"))[0]
        json_path = sorted(Path(paths["json"]).glob("*.json"))[0]
        image = tifffile.imread(image_path)
        target = tifffile.imread(gt_path)
        mask = tifffile.imread(mask_path)
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
        if image.shape != (96, 112) or target.shape != image.shape:
            raise RuntimeError("The ring generator changed the image shape.")
        if mask.shape != image.shape or mask.dtype != np.uint8:
            raise RuntimeError("The GT mask has an invalid shape or type.")
        if np.array_equal(image, target):
            raise RuntimeError("The generated input contains no ring artifact.")
        if metadata.get("mask_contains_ring_artifact") is not False:
            raise RuntimeError("The mask incorrectly includes ring artifacts.")
        if int(metadata.get("ring_count", 0)) != 10:
            raise RuntimeError("The configured ring count was not preserved.")

    configuration = default_configuration()
    prediction = torch.randn(2, 2, 32, 32, requires_grad=True)
    target = torch.rand(2, 1, 32, 32)
    mask = (torch.rand(2, 1, 32, 32) > 0.5).float()
    metadata_batch = [
        {
            "ring_count": 10,
            "ring_intensity_fraction": 0.30,
            "ring_width_pixels": 5.0,
            "ring_center_shift_pixels": 0.0,
        }
        for _index in range(2)
    ]
    for record in ring_losses:
        loss_module = import_plugin_module(record.path, "ring_feature_loss")
        values = loss_module.loss_per_sample(
            "ring_artifact",
            prediction,
            target,
            mask,
            metadata_batch,
            configuration,
            loss_default_parameters(record),
        )
        if tuple(values.shape) != (2,) or not torch.isfinite(values).all():
            raise RuntimeError(f"Invalid ring loss: {record.name}")
        values.mean().backward(retain_graph=True)
    print("Version-06 ring-artifact feature test passed.")


if __name__ == "__main__":
    main()
