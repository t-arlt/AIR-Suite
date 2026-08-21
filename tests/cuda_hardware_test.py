"""Optional real NVIDIA CUDA and multi-GPU release test.

Run this script on the target GPU system. It performs a complete forward,
selectable loss, backward and optimizer step. It is intentionally excluded
from the portable CPU regression suite.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _parse_gpu_ids(value: str) -> List[int]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Specify at least one GPU ID.")
    try:
        result = sorted({int(part) for part in values})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GPU IDs must be integers.") from exc
    if any(index < 0 for index in result):
        raise argparse.ArgumentTypeError("GPU IDs must not be negative.")
    return result


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Real CUDA/multi-GPU smoke test for version 06. The test runs "
            "forward, selectable loss, backward and an optimizer step."
        )
    )
    parser.add_argument("--gpus", type=_parse_gpu_ids, required=True)
    parser.add_argument("--network", default="unet")
    parser.add_argument("--loss", default="")
    parser.add_argument(
        "--task",
        choices=("denoising", "motion_artifact", "ring_artifact"),
        default="denoising",
    )
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--batch-per-gpu", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    physical_ids = list(args.gpus)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
        str(index) for index in physical_ids
    )

    import torch
    import torch.nn as nn

    from air_trainer.config.manager import load_configuration
    from air_trainer.core.paths import default_parameter_file
    from air_trainer.core.plugin_registry import (
        discover_all_plugins,
        import_plugin_module,
        loss_default_parameters,
    )

    if not torch.cuda.is_available():
        print("ERROR: CUDA is unavailable in this environment.")
        return 2
    visible_count = torch.cuda.device_count()
    if visible_count != len(physical_ids):
        print(
            "ERROR: visible GPU count does not match the requested list: "
            f"expected {len(physical_ids)}, visible {visible_count}."
        )
        return 3

    _generators, networks, losses, errors = discover_all_plugins(
        [str(PROJECT_ROOT)]
    )
    if errors:
        print("\n".join(errors))
        return 4
    network = next(
        (record for record in networks if record.name == args.network),
        None,
    )
    if network is None:
        print(f"ERROR: CNN plug-in '{args.network}' was not found.")
        return 5
    compatible_losses = [item for item in losses if item.supports(args.task)]
    default_name = (
        "denoising_detail_preserving"
        if args.task == "denoising"
        else "motion_composite"
    )
    selected_name = args.loss or default_name
    loss_record = next(
        (item for item in compatible_losses if item.name == selected_name),
        None,
    )
    if loss_record is None:
        available = ", ".join(item.name for item in compatible_losses)
        print(f"ERROR: loss '{selected_name}' not found. Available: {available}")
        return 6

    configuration = load_configuration(default_parameter_file())
    configuration["training"]["base_channels"] = max(
        4,
        int(args.base_channels),
    )
    configuration["training"]["patch_size"] = max(32, int(args.patch))
    use_amp = not bool(args.no_amp)
    configuration["hardware"]["use_amp"] = use_amp

    network_module = import_plugin_module(
        network.path,
        "cuda_hardware_test_network",
    )
    loss_module = import_plugin_module(
        loss_record.path,
        "cuda_hardware_test_loss",
    )
    loss_parameters = loss_default_parameters(loss_record)
    model = network_module.build_model(
        input_channels=1,
        output_channels=2,
        base_channels=int(configuration["training"]["base_channels"]),
    ).to("cuda:0")
    local_ids = list(range(visible_count))
    active_model: nn.Module = model
    if visible_count > 1:
        active_model = nn.DataParallel(
            model,
            device_ids=local_ids,
            output_device=0,
        )

    total_batch = max(1, int(args.batch_per_gpu)) * visible_count
    patch = int(configuration["training"]["patch_size"])
    images = torch.rand(total_batch, 1, patch, patch, device="cuda:0")
    target = torch.rand_like(images)
    mask = torch.zeros_like(images)
    margin = max(1, patch // 4)
    mask[..., margin:-margin, margin:-margin] = 1.0
    metadata = [{} for _index in range(total_batch)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    optimizer.zero_grad(set_to_none=True)
    try:
        autocast = torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp,
        )
    except AttributeError:
        autocast = torch.cuda.amp.autocast(
            dtype=torch.float16,
            enabled=use_amp,
        )
    with autocast:
        prediction = active_model(images)
        loss = loss_module.loss_per_sample(
            args.task,
            prediction,
            target,
            mask,
            metadata,
            configuration,
            loss_parameters,
        ).mean()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()

    print("CUDA hardware test passed.")
    print(f"CNN: {network.display_name}")
    print(f"Loss: {loss_record.display_name}")
    print(f"Task: {args.task}")
    print(f"Physical GPUs: {physical_ids}")
    print(f"Local CUDA IDs: {local_ids}")
    print(f"Total batch: {total_batch}")
    print(f"Patch: {patch} x {patch}")
    print(f"AMP: {use_amp}")
    print(f"Loss value: {float(loss.detach().cpu()):.6f}")
    for local_id, physical_id in enumerate(physical_ids):
        name = torch.cuda.get_device_name(local_id)
        peak = torch.cuda.max_memory_allocated(local_id) / (1024**2)
        print(
            f"GPU physical {physical_id} -> local {local_id}: {name}; "
            f"peak {peak:.1f} MiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
