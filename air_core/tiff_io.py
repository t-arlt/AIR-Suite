"""TIFF loading, normalization and atomic writing."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

try:
    import tifffile
except Exception:
    tifffile = None


def read_tiff(
    path: str,
    reinterpret_signed_8bit: bool = True,
) -> np.ndarray:
    """Read a numeric TIFF without forcing it to eight bit.

    Multi-page TIFF stacks with three or four planes are preserved. Color
    conversion is applied only when TIFF/Pillow metadata explicitly marks the
    source as RGB or RGBA.
    """
    array: Optional[np.ndarray] = None
    is_color = False
    if tifffile is not None:
        try:
            with tifffile.TiffFile(path) as tif:
                array = np.asarray(tif.asarray())
                if tif.pages:
                    photometric = str(tif.pages[0].photometric.name).lower()
                    is_color = photometric == "rgb"
        except Exception:
            array = None
    if array is None:
        try:
            with Image.open(path) as image:
                is_color = image.mode in {"RGB", "RGBA"}
                frames = []
                frame_count = int(getattr(image, "n_frames", 1))
                for frame_index in range(frame_count):
                    image.seek(frame_index)
                    frames.append(np.asarray(image.copy()))
                array = frames[0] if len(frames) == 1 else np.stack(frames)
        except Exception as exc:
            raise RuntimeError(f"TIFF could not be read: {path}") from exc
    array = np.asarray(array)
    if reinterpret_signed_8bit and array.dtype == np.int8:
        array = array.view(np.uint8)
    if is_color and array.ndim >= 3 and array.shape[-1] in (3, 4):
        array = np.mean(array[..., :3], axis=-1)
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"Non-numeric TIFF data type: {array.dtype}")
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def write_tiff_atomic(path: str, array: np.ndarray) -> None:
    """Write a TIFF through a temporary file and atomic replacement."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp"
    data = np.asarray(array)
    if tifffile is not None:
        tifffile.imwrite(temporary, data)
    elif data.ndim == 2:
        Image.fromarray(data).save(temporary, format="TIFF", compression=None)
    elif data.ndim == 3:
        frames = [Image.fromarray(frame) for frame in data]
        frames[0].save(
            temporary,
            format="TIFF",
            save_all=True,
            append_images=frames[1:],
            compression=None,
        )
    else:
        raise ValueError(f"Only 2-D/3-D TIFF is supported: {data.shape}")
    os.replace(temporary, path)


def normalize_array(
    array: np.ndarray,
    mode: str,
    percentile_low: float,
    percentile_high: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Normalize one numeric array to float32 in the interval [0, 1]."""
    source = np.asarray(array)
    work = source.astype(np.float32, copy=False)
    finite = work[np.isfinite(work)]
    if finite.size == 0:
        return np.zeros_like(work), {
            "low": 0.0,
            "high": 1.0,
            "dtype": str(source.dtype),
        }
    normalized_mode = str(mode).lower().strip()
    if normalized_mode == "dtype" and np.issubdtype(
        source.dtype,
        np.integer,
    ):
        info = np.iinfo(source.dtype)
        low = float(info.min)
        high = float(info.max)
    elif normalized_mode == "dtype" and np.issubdtype(
        source.dtype,
        np.floating,
    ):
        finite_minimum = float(np.min(finite))
        finite_maximum = float(np.max(finite))
        if finite_minimum >= 0.0 and finite_maximum <= 1.0:
            low, high = 0.0, 1.0
        else:
            low, high = finite_minimum, finite_maximum
    elif normalized_mode == "percentile":
        low = float(np.percentile(finite, percentile_low))
        high = float(np.percentile(finite, percentile_high))
    else:
        raise ValueError("Normalization must be 'dtype' or 'percentile'.")
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(np.min(finite))
        high = float(np.max(finite))
    if high <= low:
        high = low + 1.0
    normalized = (work - low) / (high - low)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32), {
        "low": low,
        "high": high,
        "dtype": str(source.dtype),
    }


def restore_array(
    normalized: np.ndarray,
    reference: np.ndarray,
    scale: Dict[str, Any],
) -> np.ndarray:
    """Restore normalized values to the reference dtype and value scale."""
    clipped = np.clip(normalized, 0.0, 1.0)
    low = float(scale["low"])
    high = float(scale["high"])
    restored = clipped * (high - low) + low
    dtype = np.asarray(reference).dtype
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        restored = np.clip(np.rint(restored), info.min, info.max)
        return restored.astype(dtype)
    if np.issubdtype(dtype, np.floating):
        return restored.astype(dtype)
    return restored.astype(np.float32)
