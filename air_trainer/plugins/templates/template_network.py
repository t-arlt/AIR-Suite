# -*- coding: utf-8 -*-
"""Copy this file to ``net_your_name.py`` and implement the model."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

PLUGIN_INFO: Dict[str, Any] = {
    "name": "example_network",
    "display_name": "Example Network",
    "version": "1.0",
    "tasks": ["denoising", "motion_artifact", "ring_artifact"],
    "input_multiple": 16,
    "description": "Replace with a concise model description.",
}


class ExampleNetwork(nn.Module):
    """Minimal example with the required two output channels."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        base_channels: int,
    ) -> None:
        super().__init__()
        if output_channels != 2:
            raise ValueError("The trainer requires exactly two outputs.")
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, base_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, output_channels, 1),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.layers(tensor)


def build_model(
    input_channels: int = 1,
    output_channels: int = 2,
    base_channels: int = 32,
    **_kwargs: Any,
) -> nn.Module:
    """Return a newly initialized model."""
    return ExampleNetwork(input_channels, output_channels, base_channels)


def get_model_requirements() -> Dict[str, Any]:
    """Describe spatial constraints used by cropping and batch probes."""
    return {"input_multiple": 16, "output_channels": 2}
