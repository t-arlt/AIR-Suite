"""Overlap-tile inference helpers for large TIFF planes."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def tile_starts(length: int, tile_size: int, overlap: int) -> List[int]:
    """Return complete tile starts including the far image edge."""
    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    if step <= 0:
        raise ValueError("Overlap must be smaller than tile size.")
    starts = list(range(0, length - tile_size + 1, step))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def pad_plane(
    plane: np.ndarray,
    tile_size: int,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Reflect-pad a plane to at least one complete tile."""
    height, width = plane.shape
    pad_height = max(0, tile_size - height)
    pad_width = max(0, tile_size - width)
    if pad_height == 0 and pad_width == 0:
        return plane, (0, 0)
    mode = "reflect" if min(height, width) > 1 else "edge"
    padded = np.pad(
        plane,
        ((0, pad_height), (0, pad_width)),
        mode=mode,
    )
    return padded, (pad_height, pad_width)


def blend_window(tile_size: int, mode: str = "hann") -> np.ndarray:
    """Return a positive 2-D blend window for overlap reconstruction."""
    normalized = str(mode).lower().strip()
    if normalized == "uniform":
        return np.ones((tile_size, tile_size), dtype=np.float32)
    one_dimensional = np.hanning(tile_size).astype(np.float32)
    if not np.any(one_dimensional > 0.0):
        return np.ones((tile_size, tile_size), dtype=np.float32)
    window = np.outer(one_dimensional, one_dimensional)
    return np.maximum(window, 1e-3).astype(np.float32)


def _autocast_context(torch: Any, enabled: bool) -> Any:
    try:
        return torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=enabled,
        )
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(
            dtype=torch.float16,
            enabled=enabled,
        )


def predict_plane_tiled(
    torch: Any,
    model: Any,
    plane: np.ndarray,
    device: Any,
    tile_size: int,
    overlap: int,
    total_batch: int,
    amp_enabled: bool,
    blend_mode: str,
    stop_event: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict restored intensity and mask probability for one 2-D plane."""
    padded, padding = pad_plane(plane, tile_size)
    height, width = padded.shape
    row_starts = tile_starts(height, tile_size, overlap)
    col_starts = tile_starts(width, tile_size, overlap)
    positions = [
        (top, left)
        for top in row_starts
        for left in col_starts
    ]
    window = blend_window(tile_size, blend_mode)
    restored_sum = np.zeros_like(padded, dtype=np.float32)
    mask_sum = np.zeros_like(padded, dtype=np.float32)
    weight_sum = np.zeros_like(padded, dtype=np.float32)
    model.eval()
    batch_size = max(1, int(total_batch))
    with torch.no_grad():
        for start in range(0, len(positions), batch_size):
            if stop_event.is_set():
                return plane.astype(np.float32), np.zeros_like(plane)
            batch_positions = positions[start:start + batch_size]
            tiles = np.stack(
                [
                    padded[
                        top:top + tile_size,
                        left:left + tile_size,
                    ]
                    for top, left in batch_positions
                ],
                axis=0,
            ).astype(np.float32)
            tensor = torch.from_numpy(tiles[:, None, :, :]).to(device)
            with _autocast_context(torch, amp_enabled):
                prediction = model(tensor)
            restored = torch.sigmoid(prediction[:, 1:2])
            mask_probability = torch.sigmoid(prediction[:, 0:1])
            restored_np = restored[:, 0].float().cpu().numpy()
            mask_np = mask_probability[:, 0].float().cpu().numpy()
            for index, (top, left) in enumerate(batch_positions):
                rows = slice(top, top + tile_size)
                cols = slice(left, left + tile_size)
                restored_sum[rows, cols] += restored_np[index] * window
                mask_sum[rows, cols] += mask_np[index] * window
                weight_sum[rows, cols] += window
    safe_weight = np.maximum(weight_sum, 1e-6)
    restored_result = restored_sum / safe_weight
    mask_result = mask_sum / safe_weight
    pad_height, pad_width = padding
    if pad_height:
        restored_result = restored_result[:-pad_height, :]
        mask_result = mask_result[:-pad_height, :]
    if pad_width:
        restored_result = restored_result[:, :-pad_width]
        mask_result = mask_result[:, :-pad_width]
    return restored_result.astype(np.float32), mask_result.astype(np.float32)


def required_tile_size(
    requested: int,
    required_multiple: int,
) -> int:
    """Round a tile size upward to the model's required multiple."""
    multiple = max(1, int(required_multiple))
    value = max(multiple, int(requested))
    return ((value + multiple - 1) // multiple) * multiple


def checkpoint_model_requirements(module: Any) -> Dict[str, int]:
    """Read model input requirements from a network plug-in module."""
    function = getattr(module, "get_model_requirements", None)
    if callable(function):
        value = function()
        if isinstance(value, dict):
            return {
                "input_multiple": max(
                    1,
                    int(value.get("input_multiple", 32)),
                ),
                "output_channels": max(
                    1,
                    int(value.get("output_channels", 2)),
                ),
            }
    info = getattr(module, "PLUGIN_INFO", {})
    return {
        "input_multiple": max(1, int(info.get("input_multiple", 32))),
        "output_channels": 2,
    }
