"""Fast configuration, generator and dataset-index smoke test."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> None:
    from air_trainer.config.manager import load_configuration
    from air_trainer.core.dataset_index import scan_training_records
    from air_trainer.core.paths import build_dataset_paths, default_parameter_file
    from air_trainer.core.plugin_registry import (
        discover_all_plugins,
        generator_default_parameters,
        import_plugin_module,
    )

<<<<<<< HEAD
    configuration = load_configuration(default_parameter_file())
    if configuration["application"]["version"] != "1.3.0":
        raise RuntimeError("Version 1.3.0 was not loaded from the parameter file.")
=======
    from air_core.version import SUITE_VERSION

    configuration = load_configuration(default_parameter_file())
    if configuration["application"]["version"] != SUITE_VERSION:
        raise RuntimeError("Unexpected version in the parameter file.")
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    generators, networks, losses, errors = discover_all_plugins(
        [PROJECT_ROOT]
    )
    if errors or not generators or not networks or not losses:
        raise RuntimeError(f"Plug-in discovery failed: {errors}")
    denoising = next(
        item for item in generators if item.name == "noise_denoising"
    )
    parameters = generator_default_parameters(denoising)
    parameters.update(
        {
            "height": 64,
            "width": 64,
            "images_per_series_min": 2,
            "images_per_series_max": 2,
            "output_dtypes": ["uint8"],
        }
    )
    temporary = tempfile.mkdtemp(prefix="air_trainer_smoke_")
    try:
        paths = build_dataset_paths(temporary)
        for path in paths.values():
            os.makedirs(path, exist_ok=True)
        module = import_plugin_module(denoising.path, "smoke_generator")
        generator = module.Generator(parameters)
        saved = generator.generate_series(
            paths,
            0,
            1,
            {},
            type("Stop", (), {"is_set": lambda self: False})(),
            lambda _message: None,
        )
        records = scan_training_records(paths)
        if saved != 2 or len(records) != 2:
            raise RuntimeError(
                f"Generator/index mismatch: saved={saved}, "
                f"records={len(records)}"
            )
        print("Smoke test passed.")
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()
