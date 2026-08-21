"""Validate generator, CNN and selectable loss plug-in contracts."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> None:
    """Discover every plug-in and execute compact CPU contract checks."""
    import torch

    from air_trainer.config.defaults import default_configuration
    from air_trainer.core.plugin_registry import (
        discover_all_plugins,
        generator_default_parameters,
        import_plugin_module,
        loss_default_parameters,
        validate_generator_contract,
        validate_loss_contract,
        validate_network_contract,
    )

    generators, networks, losses, errors = discover_all_plugins(
        [PROJECT_ROOT]
    )
    if errors:
        raise RuntimeError("\n".join(errors))
    if not generators or not networks or not losses:
        raise RuntimeError("Expected generators, CNNs and loss plug-ins.")

    for record in generators:
        validate_generator_contract(record)
        defaults = generator_default_parameters(record)
        if not isinstance(defaults, dict):
            raise RuntimeError(f"{record.name}: invalid generator defaults.")
        print(f"Generator OK: {record.name}")

    for record in networks:
        validate_network_contract(record)
        module = import_plugin_module(record.path, "network_contract")
        model = module.build_model(
            input_channels=1,
            output_channels=2,
            base_channels=2,
        )
        model.eval()
        with torch.no_grad():
            output = model(torch.zeros(1, 1, 32, 32))
        if tuple(output.shape) != (1, 2, 32, 32):
            raise RuntimeError(
                f"{record.name}: unexpected output {tuple(output.shape)}"
            )
        print(f"CNN OK: {record.name}")

    configuration = default_configuration()
    for record in losses:
        validate_loss_contract(record)
        module = import_plugin_module(record.path, "loss_contract")
        parameters = loss_default_parameters(record)
        prediction = torch.randn(1, 2, 16, 16, requires_grad=True)
        target = torch.rand(1, 1, 16, 16)
        mask = (torch.rand(1, 1, 16, 16) > 0.8).float()
        task = record.tasks[0]
        values = module.loss_per_sample(
            task,
            prediction,
            target,
            mask,
            [{}],
            configuration,
            parameters,
        )
        if tuple(values.shape) != (1,) or not torch.isfinite(values).all():
            raise RuntimeError(f"{record.name}: invalid loss output.")
        values.mean().backward()
        print(f"Loss OK: {record.name}")


if __name__ == "__main__":
    main()
