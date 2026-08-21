# -*- coding: utf-8 -*-
"""Copy this file to ``gen_your_name.py`` and implement generation."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

PLUGIN_INFO: Dict[str, Any] = {
    "name": "example_generator",
    "display_name": "Example Generator",
    "version": "1.0",
    "tasks": ["denoising"],
    "description": "Replace with a concise generator description.",
}


def get_default_parameters() -> Dict[str, Any]:
    """Return JSON-serializable values shown in the settings dialog."""
    return {
        "prefix": "example_",
        "height": 512,
        "width": 512,
        "images_per_series": 8,
    }


def _atomic_tiff(path: str, array: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp"
    Image.fromarray(array).save(temporary, format="TIFF")
    os.replace(temporary, path)


def _atomic_json(path: str, value: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=4)
    os.replace(temporary, path)


class Generator:
    """Generate complete IMAGE/GT/MASK/JSON sample quartets."""

    def __init__(self, parameters: Optional[Dict[str, Any]] = None) -> None:
        self.parameters = get_default_parameters()
        if parameters:
            self.parameters.update(parameters)

    def generate_series(
        self,
        paths: Dict[str, str],
        sample_index: int,
        cycle: int,
        policy: Dict[str, Any],
        stop_event: Any,
        log: Any,
    ) -> int:
        """Generate one series and return the number of complete images."""
        height = int(self.parameters["height"])
        width = int(self.parameters["width"])
        count = int(self.parameters["images_per_series"])
        saved = 0
        for image_index in range(count):
            if stop_event.is_set():
                break
            target = np.zeros((height, width), dtype=np.uint8)
            image = target.copy()
            mask = np.zeros_like(target)
            identifier = (
                f"{self.parameters['prefix']}sample_{sample_index:05d}_"
                f"img{image_index:04d}"
            )
            _atomic_tiff(
                os.path.join(paths["gt"], f"{identifier}_GT.tif"),
                target,
            )
            _atomic_tiff(
                os.path.join(paths["mask"], f"{identifier}_MASK.tif"),
                mask,
            )
            _atomic_json(
                os.path.join(paths["json"], f"{identifier}.json"),
                {
                    "cycle": cycle,
                    "sample_index": sample_index,
                    "image_index": image_index,
                    "difficulty": policy.get("difficulty", 0.0),
                },
            )
            # Publish IMAGE last so the dataset index never sees a partial pair.
            _atomic_tiff(
                os.path.join(paths["images"], f"{identifier}.tif"),
                image,
            )
            saved += 1
        log(f"Example generator saved {saved} images.")
        return saved
