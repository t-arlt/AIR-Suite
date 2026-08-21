# -*- coding: utf-8 -*-
"""U-Net with ASPP bottleneck plugin."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUGIN_INFO: Dict[str, Any] = {
    "name": "unet_aspp",
    "display_name": "U-Net ASPP",
    "version": "1.0",
    "tasks": ["denoising", "motion_artifact", "ring_artifact"],
    "input_multiple": 32,
    "description": "U-Net with atrous spatial pyramid pooling.",
}


class DoubleConv(nn.Module):
    """Two convolution blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.block(tensor)


class ASPP(nn.Module):
    """Atrous spatial pyramid pooling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rates: Sequence[int] = (1, 6, 12, 18),
    ) -> None:
        super().__init__()
        branches = []
        for rate in rates:
            kernel = 1 if rate == 1 else 3
            padding = 0 if rate == 1 else rate
            branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel,
                        padding=padding,
                        dilation=rate,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            )
        self.branches = nn.ModuleList(branches)
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(
                out_channels * (len(rates) + 1),
                out_channels,
                1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        size = tensor.shape[-2:]
        features = [branch(tensor) for branch in self.branches]
        pooled = F.interpolate(
            self.pool(tensor),
            size=size,
            mode="bilinear",
            align_corners=False,
        )
        return self.project(torch.cat((*features, pooled), dim=1))


class UNetASPP(nn.Module):
    """U-Net with an ASPP bottleneck."""

    def __init__(
        self,
        input_channels: int = 1,
        output_channels: int = 2,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(input_channels, base_channels)
        self.enc2 = DoubleConv(base_channels, base_channels * 2)
        self.enc3 = DoubleConv(base_channels * 2, base_channels * 4)
        self.enc4 = DoubleConv(base_channels * 4, base_channels * 8)
        self.bottleneck = ASPP(base_channels * 8, base_channels * 16)
        self.up4 = nn.ConvTranspose2d(
            base_channels * 16,
            base_channels * 8,
            2,
            2,
        )
        self.dec4 = DoubleConv(base_channels * 16, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(
            base_channels * 8,
            base_channels * 4,
            2,
            2,
        )
        self.dec3 = DoubleConv(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(
            base_channels * 4,
            base_channels * 2,
            2,
            2,
        )
        self.dec2 = DoubleConv(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(
            base_channels * 2,
            base_channels,
            2,
            2,
        )
        self.dec1 = DoubleConv(base_channels * 2, base_channels)
        self.output = nn.Conv2d(base_channels, output_channels, 1)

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
        bottleneck = self.bottleneck(self.pool(enc4))
        dec4 = self._match(self.up4(bottleneck), enc4)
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
    """Build the network expected by the trainer."""
    return UNetASPP(input_channels, output_channels, base_channels)


def get_model_requirements() -> Dict[str, Any]:
    """Return input constraints used by the trainer."""
    return {"input_multiple": 32, "output_channels": 2}
