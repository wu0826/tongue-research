from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SegmentationModelSkeleton(nn.Module):
    """Shared segmentation base class for concrete model implementations."""

    def __init__(
        self,
        model_name: str,
        in_channels: int = 3,
        num_classes: int = 1,
        hidden_dim: int = 32,
        implementation_status: str = "placeholder",
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.implementation_status = implementation_status

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        raise NotImplementedError(f"{self.model_name} forward() is not implemented yet.")

    def package_output(self, logits: Tensor, **extra_outputs: Tensor) -> dict[str, Tensor]:
        outputs = {"logits": logits}
        outputs.update(extra_outputs)
        return outputs

    def describe(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "hidden_dim": self.hidden_dim,
            "status": self.implementation_status,
        }


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        if padding is None:
            padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct(in_channels, out_channels),
            ConvNormAct(out_channels, out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DownsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.downsample = ConvNormAct(in_channels, out_channels, stride=2)
        self.refine = ConvBlock(out_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = self.downsample(x)
        return self.refine(x)


class UpsampleFuseBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.fuse = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)
