# -*- coding: utf-8 -*-
"""U-Net with a smaller spatial bottleneck and capped channels."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUGIN_INFO: Dict[str, Any] = {
    "name": "unet_small_bottleneck",
    "display_name": "U-Net Small Bottleneck",
    "version": "1.0",
    "tasks": ["denoising", "motion_artifact", "ring_artifact"],
    "input_multiple": 32,
    "description": (
        "Five pooling stages reduce the bottleneck spatial size. "
        "Channels are capped at 8x base to limit memory use."
    ),
}


def _group_count(channels: int) -> int:
    """Return a GroupNorm group count that divides the channels."""
    groups = min(8, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return max(1, groups)


class DoubleConv(nn.Module):
    """Two convolution blocks using batch-size-independent GroupNorm."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = _group_count(out_channels)
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.block(tensor)


class SmallBottleneckUNet(nn.Module):
    """U-Net with five downsamplings and a channel-capped bottleneck."""

    def __init__(
        self,
        input_channels: int = 1,
        output_channels: int = 2,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 8,
            base_channels * 8,
        ]
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(input_channels, channels[0])
        self.enc2 = DoubleConv(channels[0], channels[1])
        self.enc3 = DoubleConv(channels[1], channels[2])
        self.enc4 = DoubleConv(channels[2], channels[3])
        self.enc5 = DoubleConv(channels[3], channels[4])
        self.bottleneck = DoubleConv(channels[4], channels[5])
        self.up5 = nn.ConvTranspose2d(channels[5], channels[4], 2, 2)
        self.dec5 = DoubleConv(channels[4] * 2, channels[4])
        self.up4 = nn.ConvTranspose2d(channels[4], channels[3], 2, 2)
        self.dec4 = DoubleConv(channels[3] * 2, channels[3])
        self.up3 = nn.ConvTranspose2d(channels[3], channels[2], 2, 2)
        self.dec3 = DoubleConv(channels[2] * 2, channels[2])
        self.up2 = nn.ConvTranspose2d(channels[2], channels[1], 2, 2)
        self.dec2 = DoubleConv(channels[1] * 2, channels[1])
        self.up1 = nn.ConvTranspose2d(channels[1], channels[0], 2, 2)
        self.dec1 = DoubleConv(channels[0] * 2, channels[0])
        self.output = nn.Conv2d(channels[0], output_channels, 1)

    @staticmethod
    def _match(
        tensor: torch.Tensor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if tensor.shape[-2:] != reference.shape[-2:]:
            tensor = F.interpolate(
                tensor,
                size=reference.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return tensor

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        input_size = tensor.shape[-2:]
        enc1 = self.enc1(tensor)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        enc5 = self.enc5(self.pool(enc4))
        bottleneck = self.bottleneck(self.pool(enc5))
        dec5 = self._match(self.up5(bottleneck), enc5)
        dec5 = self.dec5(torch.cat((dec5, enc5), dim=1))
        dec4 = self._match(self.up4(dec5), enc4)
        dec4 = self.dec4(torch.cat((dec4, enc4), dim=1))
        dec3 = self._match(self.up3(dec4), enc3)
        dec3 = self.dec3(torch.cat((dec3, enc3), dim=1))
        dec2 = self._match(self.up2(dec3), enc2)
        dec2 = self.dec2(torch.cat((dec2, enc2), dim=1))
        dec1 = self._match(self.up1(dec2), enc1)
        dec1 = self.dec1(torch.cat((dec1, enc1), dim=1))
        output = self.output(dec1)
        if output.shape[-2:] != input_size:
            output = F.interpolate(
                output,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )
        return output


def build_model(
    input_channels: int = 1,
    output_channels: int = 2,
    base_channels: int = 32,
    **_kwargs: Any,
) -> nn.Module:
    """Build the small-bottleneck network."""
    return SmallBottleneckUNet(
        input_channels,
        output_channels,
        base_channels,
    )


def get_model_requirements() -> Dict[str, Any]:
    """Return input constraints used by the trainer."""
    return {"input_multiple": 32, "output_channels": 2}
