"""Exercise the disposable auto-batch probe fallback without CUDA."""

from __future__ import annotations

import copy
import os
import shutil
import sys
import tempfile

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> None:
    from air_trainer.config.manager import load_configuration
    from air_trainer.core.paths import default_parameter_file
    from air_trainer.core.plugin_registry import discover_all_plugins
    from air_trainer.training.batch_probe import find_safe_batch_size

    configuration = copy.deepcopy(load_configuration(default_parameter_file()))
    configuration["training"]["base_channels"] = 4
    configuration["training"]["patch_size"] = 32
    configuration["hardware"]["use_amp"] = False
    settings = configuration["hardware"]["auto_batch"]
    settings["enabled"] = True
    settings["minimum_per_gpu"] = 1
    settings["maximum_per_gpu"] = 1
    settings["safety_factor"] = 1.0
    settings["probe_timeout_seconds"] = 45
    settings["reuse_cache"] = False

    _generators, networks, losses, errors = discover_all_plugins(
        [PROJECT_ROOT]
    )
    if errors:
        raise RuntimeError("\n".join(errors))
    network = next(item for item in networks if item.name == "unet")
    loss = next(
        item
        for item in losses
        if item.name == "denoising_detail_preserving"
    )

    temporary = tempfile.mkdtemp(prefix="air_batch_probe_isolation_")
    try:
        messages = []
        result = find_safe_batch_size(
            network,
            loss,
            "denoising",
            configuration,
            [0],
            os.path.join(temporary, "cache.json"),
            messages.append,
        )
        if result != 1:
            raise RuntimeError(f"Unexpected probe fallback: {result}")
        if not any("probe" in message.lower() for message in messages):
            raise RuntimeError("Auto-batch probe emitted no diagnostics.")
        print("Disposable auto-batch isolation test passed.")
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    main()
