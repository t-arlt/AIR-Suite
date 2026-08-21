"""Optional real CUDA and multi-GPU test for AIR Inference Studio."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _gpu_ids(value: str) -> List[int]:
    try:
        result = sorted(
            {int(part.strip()) for part in value.split(",") if part.strip()}
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GPU IDs must be integers.") from exc
    if not result or any(value < 0 for value in result):
        raise argparse.ArgumentTypeError("Specify non-negative GPU IDs.")
    return result


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run AIR Inference forward and overlap-tile reconstruction on "
            "one or more physical NVIDIA GPUs."
        )
    )
    parser.add_argument("--gpus", type=_gpu_ids, required=True)
    parser.add_argument("--network", default="unet")
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--batch-per-gpu", type=int, default=1)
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
        str(value) for value in physical_ids
    )

    import numpy as np
    import torch
    import torch.nn as nn

    from air_inference.processing.tiling import predict_plane_tiled
    from air_trainer.core.plugin_registry import (
        discover_all_plugins,
        import_plugin_module,
    )

    if not torch.cuda.is_available():
        print("ERROR: CUDA is unavailable.")
        return 2
    visible = torch.cuda.device_count()
    if visible != len(physical_ids):
        print(
            "ERROR: visible CUDA count differs from the physical selection: "
            f"expected {len(physical_ids)}, got {visible}."
        )
        return 3
    networks = discover_all_plugins([str(PROJECT_ROOT)])[1]
    record = next(
        (item for item in networks if item.name == args.network),
        None,
    )
    if record is None:
        print(f"ERROR: network '{args.network}' was not found.")
        return 4
    module = import_plugin_module(record.path, "inference_cuda_test_network")
    model = module.build_model(
        input_channels=1,
        output_channels=2,
        base_channels=max(4, int(args.base_channels)),
    ).to("cuda:0")
    active_model: nn.Module = model
    local_ids = list(range(visible))
    if visible > 1:
        active_model = nn.DataParallel(
            model,
            device_ids=local_ids,
            output_device=0,
        )
    tile_size = max(32, int(args.tile_size))
    overlap = min(max(0, int(args.overlap)), tile_size - 1)
    plane = np.random.default_rng(42).random(
        (tile_size * 2, tile_size * 2),
        dtype=np.float32,
    )

    class NeverStop:
        @staticmethod
        def is_set() -> bool:
            return False

    restored, mask = predict_plane_tiled(
        torch,
        active_model,
        plane,
        torch.device("cuda:0"),
        tile_size,
        overlap,
        max(1, int(args.batch_per_gpu)) * visible,
        not bool(args.no_amp),
        "hann",
        NeverStop(),
    )
    torch.cuda.synchronize()
    assert restored.shape == plane.shape
    assert mask.shape == plane.shape
    assert np.isfinite(restored).all()
    assert np.isfinite(mask).all()
    print("AIR Inference CUDA hardware test passed.")
    print(f"Network: {record.display_name}")
    print(f"Physical GPUs: {physical_ids}")
    print(f"Local CUDA IDs: {local_ids}")
    print(f"Tile size: {tile_size}; overlap: {overlap}")
    print(f"Batch per GPU: {max(1, int(args.batch_per_gpu))}")
    for local_id, physical_id in enumerate(physical_ids):
        peak = torch.cuda.max_memory_allocated(local_id) / (1024**2)
        name = torch.cuda.get_device_name(local_id)
        print(
            f"GPU physical {physical_id} -> local {local_id}: {name}; "
            f"peak {peak:.1f} MiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
