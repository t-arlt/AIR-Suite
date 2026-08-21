"""Tiled inference helpers for previewing unpaired real TIFF data."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from air_trainer.core.tiff_io import normalize_array, read_tiff


def real_tiff_files(root: str, recursive: bool) -> List[str]:
    """Return deterministic TIFF paths from a real-data directory."""
    if not root or not os.path.isdir(root):
        return []
    files: List[str] = []
    if recursive:
        for directory, _subdirectories, filenames in os.walk(root):
            for filename in filenames:
                if filename.lower().endswith((".tif", ".tiff")):
                    files.append(os.path.join(directory, filename))
    else:
        files = [
            os.path.join(root, filename)
            for filename in os.listdir(root)
            if filename.lower().endswith((".tif", ".tiff"))
        ]
    return sorted(files)


def load_real_preview_plane(
    root: str,
    epoch: int,
    configuration: Dict[str, Any],
) -> Tuple[np.ndarray, str]:
    """Load a deterministic real TIFF plane and normalize it to [0, 1]."""
    preview = configuration["preview"]
    files = real_tiff_files(root, bool(preview.get("real_recursive", True)))
    if not files:
        raise FileNotFoundError("No TIFF files were found in the real-data directory.")
    file_index = (max(1, int(epoch)) - 1) % len(files)
    path = files[file_index]
    array = read_tiff(
        path,
        bool(
            configuration["training"].get(
                "reinterpret_signed_8bit_as_uint8",
                True,
            )
        ),
    )
    if array.ndim == 3:
        plane_index = (max(1, int(epoch)) - 1) % array.shape[0]
        plane = array[plane_index]
        source_name = f"{os.path.basename(path)} · plane {plane_index}"
    elif array.ndim == 2:
        plane = array
        source_name = os.path.basename(path)
    else:
        raise ValueError(
            "Real-data TIFF is not two- or three-dimensional: "
            f"{array.shape}"
        )
    normalized, _scale = normalize_array(
        plane,
        str(preview.get("real_normalization", "percentile")),
        float(preview.get("real_percentile_low", 0.5)),
        float(preview.get("real_percentile_high", 99.5)),
    )
    return normalized.astype(np.float32), source_name


def _tile_starts(length: int, tile_size: int, overlap: int) -> List[int]:
    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    if step <= 0:
        raise ValueError("real_overlap must be smaller than real_tile_size.")
    starts = list(range(0, length - tile_size + 1, step))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def _pad_to_tile(
    plane: np.ndarray,
    tile_size: int,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    height, width = plane.shape
    pad_height = max(0, tile_size - height)
    pad_width = max(0, tile_size - width)
    if pad_height == 0 and pad_width == 0:
        return plane, (0, 0)
    mode = "reflect" if height > 1 and width > 1 else "edge"
    padded = np.pad(
        plane,
        ((0, pad_height), (0, pad_width)),
        mode=mode,
    )
    return padded, (pad_height, pad_width)


def _weight_window(tile_size: int) -> np.ndarray:
    """Return a positive Hann-like blend window for seam-free tiling."""
    if tile_size <= 2:
        return np.ones((tile_size, tile_size), dtype=np.float32)
    one_dimensional = np.hanning(tile_size).astype(np.float32)
    window = np.outer(one_dimensional, one_dimensional)
    window = np.maximum(window, 1e-3)
    return window.astype(np.float32)


def predict_real_plane_tiled(
    torch: Any,
    active_model: Any,
    plane: np.ndarray,
    device: Any,
    amp_enabled: bool,
    configuration: Dict[str, Any],
    stop_event: Any,
    required_multiple: int,
    autocast_factory: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict one potentially large real plane with overlapping tiles."""
    preview = configuration["preview"]
    requested = max(32, int(preview.get("real_tile_size", 512)))
    multiple = max(1, int(required_multiple))
    tile_size = max(multiple, requested - requested % multiple)
    overlap = max(0, int(preview.get("real_overlap", 96)))
    overlap = min(overlap, tile_size - 1)
    padded, padding = _pad_to_tile(plane, tile_size)
    height, width = padded.shape
    restored_sum = np.zeros((height, width), dtype=np.float32)
    mask_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)
    weights = _weight_window(tile_size)
    row_starts = _tile_starts(height, tile_size, overlap)
    column_starts = _tile_starts(width, tile_size, overlap)
    active_model.eval()
    with torch.no_grad():
        for top in row_starts:
            for left in column_starts:
                if stop_event.is_set():
                    return plane, np.full_like(plane, 0.5, dtype=np.float32)
                tile = padded[
                    top:top + tile_size,
                    left:left + tile_size,
                ]
                tensor = torch.from_numpy(tile).unsqueeze(0).unsqueeze(0)
                tensor = tensor.to(device)
                with autocast_factory(torch, amp_enabled):
                    prediction = active_model(tensor)
                restored = torch.sigmoid(prediction[0, 1])
                probability = torch.sigmoid(prediction[0, 0])
                restored_array = restored.detach().float().cpu().numpy()
                probability_array = probability.detach().float().cpu().numpy()
                rows = slice(top, top + tile_size)
                columns = slice(left, left + tile_size)
                restored_sum[rows, columns] += restored_array * weights
                mask_sum[rows, columns] += probability_array * weights
                weight_sum[rows, columns] += weights
    weight_sum = np.maximum(weight_sum, 1e-6)
    restored_result = restored_sum / weight_sum
    mask_result = mask_sum / weight_sum
    pad_height, pad_width = padding
    if pad_height:
        restored_result = restored_result[:-pad_height, :]
        mask_result = mask_result[:-pad_height, :]
    if pad_width:
        restored_result = restored_result[:, :-pad_width]
        mask_result = mask_result[:, :-pad_width]
    return restored_result.astype(np.float32), mask_result.astype(np.float32)
