"""Portable CPU integration test for AIR Inference Studio."""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import csv
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import tifffile

from air_inference import InferenceEngine
from air_trainer.core.paths import plugin_root
from air_trainer.core.plugin_registry import (
    discover_all_plugins,
    import_plugin_module,
)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _create_checkpoint(path: Path) -> None:
    import torch

    networks = discover_all_plugins([plugin_root()])[1]
    record = next(item for item in networks if item.name == "unet")
    module = import_plugin_module(record.path, "inference_test_network")
    model = module.build_model(
        input_channels=1,
        output_channels=2,
        base_channels=4,
    )
    checkpoint: Dict[str, object] = {
        "application_version": "1.1.0",
        "task": "denoising",
        "network_name": "unet",
        "network_file": os.path.basename(record.path),
        "network_version": record.version,
        "network_hash": "legacy-source-hash",
        "loss_name": "generic_l1",
        "model_state": model.state_dict(),
        "optimizer_state": {},
        "scheduler_state": {},
        "scaler_state": {},
        "epoch": 3,
        "best_validation": 0.123,
        "last_validation": 0.130,
        "history": {
            "train": [0.3, 0.2, 0.1],
            "validation": [0.25, 0.15, 0.13],
            "psnr": [20.0, 21.0, 22.0],
            "ssim": [0.80, 0.82, 0.84],
            "mae": [0.10, 0.08, 0.06],
            "mask_dice": [0.5, 0.6, 0.7],
        },
        "batch_per_gpu": 1,
        "base_channels": 4,
        "patch_size": 32,
        "normalization_policy": {
            "mode": "percentile",
            "percentile_low": 1.0,
            "percentile_high": 99.0,
            "reinterpret_signed_8bit_as_uint8": True,
            "source": "trainer_training",
        },
        "saved_at": "2026-08-19T00:00:00",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def _create_images(root: Path) -> Dict[str, Path]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "nested").mkdir()
    def plane(height: int, width: int) -> np.ndarray:
        y_coord, x_coord = np.mgrid[0:height, 0:width]
        maximum = max(1.0, float(height + width - 2))
        return ((x_coord + y_coord) / maximum).astype(np.float32)

    image_u8 = plane(32, 32)
    image_u16 = plane(40, 48)
    image_f32 = plane(33, 51)
    stack_plane = plane(36, 44)
    paths = {
        "u8": root / "u8.tif",
        "u16": root / "nested" / "u16.tif",
        "f32": root / "nested" / "f32.tif",
        "stack": root / "stack.tif",
    }
    tifffile.imwrite(
        paths["u8"],
        np.rint(image_u8 * 255.0).astype(np.uint8),
    )
    tifffile.imwrite(
        paths["u16"],
        np.rint(image_u16 * 65535.0).astype(np.uint16),
        resolution=(3.0, 4.0),
    )
    tifffile.imwrite(paths["f32"], image_f32.astype(np.float32))
    stack = np.stack(
        (stack_plane, stack_plane * 0.8, stack_plane * 0.6),
        axis=0,
    )
    tifffile.imwrite(paths["stack"], stack.astype(np.float32))
    tifffile.imwrite(
        root / "u8_GT.tif",
        np.rint(image_u8 * 255.0).astype(np.uint8),
    )
    return paths


def main() -> int:
    """Run model scanning, preview, recursive inference and resume checks."""
    with tempfile.TemporaryDirectory(prefix="air_inference_test_") as temp:
        root = Path(temp)
        model_path = (
            root
            / "models"
            / "denoising"
            / "checkpoints"
            / "unet"
            / "best_model.pt"
        )
        _create_checkpoint(model_path)
        input_root = root / "input"
        source_paths = _create_images(input_root)
        original_hashes = {name: _hash(path) for name, path in source_paths.items()}
        output_root = root / "output"
        engine = InferenceEngine(
            overrides={
                "hardware": {"auto_batch": {"enabled": False}},
                "inference": {"tile_size": 32, "overlap": 8},
                "application": {
                    "create_preview_png": True,
                    "create_confidence_maps": True,
                    "create_summary_graphs": True,
                },
            }
        )
        models = engine.scan_models(str(root / "models"))
        assert len(models) == 1
        assert models[0].task == "denoising"
        assert models[0].network_name == "unet"
        assert abs(models[0].validation_loss - 0.123) < 1e-8
        assert models[0].compatibility_status in {
            "architecture-compatible",
            "legacy-compatible",
        }
        assert models[0].loadable
        assert models[0].normalization_policy["percentile_low"] == 1.0

        preview = engine.preview(
            str(source_paths["u8"]),
            str(input_root),
            models[0],
            gpu_ids=[],
        )
        assert os.path.isfile(preview.preview_path)
        assert preview.metrics["normalization_source"] == (
            "trainer_training"
        )

        result = engine.process_folder(
            input_root=str(input_root),
            model=models[0],
            output_root=str(output_root),
            gpu_ids=[],
        )
        assert result.processed == 4
        assert result.failed == 0
        assert os.path.isfile(result.csv_path)
        assert os.path.isfile(result.summary_png)
        assert os.path.isfile(result.ranking_png)
        assert os.path.isfile(result.run_manifest_path)
        assert result.run_id
        with open(
            result.run_manifest_path,
            "r",
            encoding="utf-8",
        ) as handle:
            manifest = json.load(handle)
        assert manifest["run_id"] == result.run_id
        assert manifest["status"] == "complete"
        assert manifest["resolved_execution"]["batch_per_gpu_final"] == 1
        assert manifest["resolved_execution"]["retry_count"] == 0
        assert manifest["model"]["normalization_policy"]["source"] == (
            "trainer_training"
        )

        for name, source_path in source_paths.items():
            relative = source_path.relative_to(input_root)
            restored_path = output_root / relative
            confidence_path = restored_path.with_name(
                f"{restored_path.stem}_confidence.tif"
            )
            preview_path = restored_path.with_name(
                f"{restored_path.stem}_preview.png"
            )
            assert restored_path.is_file()
            assert confidence_path.is_file()
            assert preview_path.is_file()
            source = tifffile.imread(source_path)
            restored = tifffile.imread(restored_path)
            assert restored.shape == source.shape, name
            assert restored.dtype == source.dtype, name
            assert _hash(source_path) == original_hashes[name], name
            if name == "u16":
                with tifffile.TiffFile(restored_path) as tif:
                    x_resolution = tif.pages[0].tags["XResolution"].value
                    y_resolution = tif.pages[0].tags["YResolution"].value
                assert abs(float(x_resolution[0]) / x_resolution[1] - 3.0) < 1e-6
                assert abs(float(y_resolution[0]) / y_resolution[1] - 4.0) < 1e-6

        with open(result.csv_path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 4
        assert all(row["status"] == "processed" for row in rows)
        assert any(row["reference_psnr"] for row in rows)
        assert all(row["run_id"] == result.run_id for row in rows)
        assert all(row["normalization_source"] for row in rows)
        assert all(row["network_compatibility"] for row in rows)

        second = engine.process_folder(
            input_root=str(input_root),
            model=models[0],
            output_root=str(output_root),
            gpu_ids=[],
        )
        assert second.processed == 0
        assert second.skipped == 4

    print("AIR Inference CPU integration test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
