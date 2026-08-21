# -*- coding: utf-8 -*-
"""Attention U-Net plugin for the restoration trainer."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUGIN_INFO: Dict[str, Any] = {
    "name": "attention_unet",
    "display_name": "Attention U-Net",
    "version": "1.0",
    "tasks": ["denoising", "motion_artifact", "ring_artifact"],
    "input_multiple": 32,
    "description": "U-Net with attention gates on all skip paths.",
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


class AttentionGate(nn.Module):
    """Gate a skip tensor using the decoder context."""

    def __init__(
        self,
        gate_channels: int,
        skip_channels: int,
        inner_channels: int,
    ) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(gate_channels, inner_channels, 1, bias=False),
            nn.BatchNorm2d(inner_channels),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(skip_channels, inner_channels, 1, bias=False),
            nn.BatchNorm2d(inner_channels),
        )
        self.score = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inner_channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        gate: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        if gate.shape[-2:] != skip.shape[-2:]:
            gate = F.interpolate(
                gate,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return skip * self.score(self.gate(gate) + self.skip(skip))


class AttentionUNet(nn.Module):
    """Attention U-Net with four pooling stages."""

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
        self.bottleneck = DoubleConv(base_channels * 8, base_channels * 16)
        self.up4 = nn.ConvTranspose2d(
            base_channels * 16,
            base_channels * 8,
            2,
            2,
        )
        self.att4 = AttentionGate(
            base_channels * 8,
            base_channels * 8,
            base_channels * 4,
        )
        self.dec4 = DoubleConv(base_channels * 16, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(
            base_channels * 8,
            base_channels * 4,
            2,
            2,
        )
        self.att3 = AttentionGate(
            base_channels * 4,
            base_channels * 4,
            base_channels * 2,
        )
        self.dec3 = DoubleConv(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(
            base_channels * 4,
            base_channels * 2,
            2,
            2,
        )
        self.att2 = AttentionGate(
            base_channels * 2,
            base_channels * 2,
            base_channels,
        )
        self.dec2 = DoubleConv(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(
            base_channels * 2,
            base_channels,
            2,
            2,
        )
        self.att1 = AttentionGate(
            base_channels,
            base_channels,
            max(1, base_channels // 2),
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
        dec4 = self.dec4(torch.cat((dec4, self.att4(dec4, enc4)), 1))
        dec3 = self._match(self.up3(dec4), enc3)
        dec3 = self.dec3(torch.cat((dec3, self.att3(dec3, enc3)), 1))
        dec2 = self._match(self.up2(dec3), enc2)
        dec2 = self.dec2(torch.cat((dec2, self.att2(dec2, enc2)), 1))
        dec1 = self._match(self.up1(dec2), enc1)
        dec1 = self.dec1(torch.cat((dec1, self.att1(dec1, enc1)), 1))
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
    return AttentionUNet(input_channels, output_channels, base_channels)


def get_model_requirements() -> Dict[str, Any]:
    """Return input constraints used by the trainer."""
    return {"input_multiple": 32, "output_channels": 2}
