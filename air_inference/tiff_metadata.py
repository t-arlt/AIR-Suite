"""Best-effort TIFF metadata preservation using the Trainer I/O stack."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np

from air_core.tiff_io import read_tiff

try:
    import tifffile
except Exception:
    tifffile = None


def read_tiff_with_metadata(
    path: str,
    reinterpret_signed_8bit: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Read a TIFF and capture safe spatial metadata when available."""
    array = read_tiff(path, reinterpret_signed_8bit)
    metadata: Dict[str, Any] = {
        "source_path": os.path.abspath(path),
        "dtype": str(array.dtype),
        "shape": list(array.shape),
    }
    if tifffile is None:
        return array, metadata
    try:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            metadata["photometric"] = str(page.photometric.name).lower()
            metadata["description"] = page.description or ""
            tags = page.tags
            if "XResolution" in tags and "YResolution" in tags:
                x_value = tags["XResolution"].value
                y_value = tags["YResolution"].value
                metadata["resolution"] = [
                    float(x_value[0]) / max(1.0, float(x_value[1])),
                    float(y_value[0]) / max(1.0, float(y_value[1])),
                ]
            if "ResolutionUnit" in tags:
                unit = tags["ResolutionUnit"].value
                metadata["resolutionunit"] = str(
                    getattr(unit, "name", unit)
                ).lower()
    except Exception:
        pass
    return array, metadata


def _photometric_value(metadata: Dict[str, Any]) -> Optional[str]:
    value = str(metadata.get("photometric", "")).lower()
    if value in {"minisblack", "miniswhite"}:
        return value
    return None


def write_tiff_preserving(
    path: str,
    array: np.ndarray,
    metadata: Dict[str, Any],
    preserve_resolution: bool = True,
) -> None:
    """Atomically write TIFF data while preserving safe source metadata."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = f"{path}.tmp"
    data = np.asarray(array)
    if tifffile is None:
        from air_core.tiff_io import write_tiff_atomic

        write_tiff_atomic(path, data)
        return
    options: Dict[str, Any] = {
        "photometric": _photometric_value(metadata),
        "metadata": None,
    }
    if not options["photometric"]:
        options.pop("photometric")
    description = str(metadata.get("description", "")).strip()
    if description:
        options["description"] = description
    if preserve_resolution and metadata.get("resolution"):
        resolution = metadata["resolution"]
        if isinstance(resolution, (list, tuple)) and len(resolution) == 2:
            options["resolution"] = tuple(float(value) for value in resolution)
        unit = str(metadata.get("resolutionunit", "")).upper()
        if unit in {"INCH", "CENTIMETER"}:
            options["resolutionunit"] = unit
    tifffile.imwrite(temporary, data, **options)
    os.replace(temporary, path)
