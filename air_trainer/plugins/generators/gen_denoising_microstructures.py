# -*- coding: utf-8 -*-
"""High-density 1-5 pixel detail generator for denoising training."""

from __future__ import annotations

from typing import Any, Dict, Optional

from air_trainer.plugins.generators.gen_denoising import (
    Generator as BaseGenerator,
)
from air_trainer.plugins.generators.gen_denoising import (
    get_default_parameters as base_default_parameters,
)

PLUGIN_INFO: Dict[str, Any] = {
    "name": "noise_denoising_microstructures",
    "display_name": "Denoising · 1-5 px Microstructures",
    "version": "1.0",
    "tasks": ["denoising"],
    "description": (
        "Specialized denoising generator with dense 1-5 pixel clean "
        "structures that must remain visible after restoration."
    ),
}


def get_default_parameters() -> Dict[str, Any]:
    """Return defaults biased toward dense microstructure preservation."""
    values = base_default_parameters()
    values.update(
        {
            "prefix": "denoise_micro_",
            "shapes_min": 2,
            "shapes_max": 12,
            "lines_min": 2,
            "lines_max": 10,
            "micro_structure_count_min": 450,
            "micro_structure_count_max": 1800,
            "micro_structure_size_min": 1,
            "micro_structure_size_max": 5,
            "micro_structure_contrast_min": 0.05,
            "micro_structure_contrast_max": 0.85,
            "white_noise_std_max": 0.090,
            "pink_noise_std_max": 0.075,
        }
    )
    return values


class Generator(BaseGenerator):
    """Use the base implementation with microstructure-heavy defaults."""

    def __init__(self, parameters: Optional[Dict[str, Any]] = None) -> None:
        values = get_default_parameters()
        if parameters:
            values.update(parameters)
        super().__init__(values)
