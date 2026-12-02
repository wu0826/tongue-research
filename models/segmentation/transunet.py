from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .base import ConvBlock, DownsampleBlock, SegmentationModelSkeleton, UpsampleFuseBlock


class InterpolatedPositionEmbedding(nn.Module):
    def __init__(self, channels: int, base_grid_size: tuple[int, int] = (14, 14)) -> None:
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(1, channels, *base_grid_size))
        # The former default truncation bounds were 100 standard deviations apart.
        # Direct normal sampling preserves the intended scale and avoids inverse-erf endpoints.
        nn.init.normal_(self.embedding, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-2:] == self.embedding.shape[-2:]:
            return x + self.embedding

        position_embedding = F.interpolate(
            self.embedding,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return x + position_embedding


def _resolve_attention_heads(channels: int, requested_heads: int) -> int:
    if channels % requested_heads == 0:
        return requested_heads

    for candidate in range(requested_heads - 1, 0, -1):
        if channels % candidate == 0:
            return candidate

    return 1


class TransUNet(SegmentationModelSkeleton):
    """Minimal but trainable TransUNet-style baseline for tongue segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        hidden_dim: int = 32,
        transformer_layers: int = 2,
        transformer_heads: int = 8,
        transformer_dropout: float = 0.1,
        transformer_mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__(
            model_name="transunet",
            in_channels=in_channels,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            implementation_status="trainable_minimal",
        )
        encoder_channels = [
            hidden_dim,
            hidden_dim * 2,
            hidden_dim * 4,
            hidden_dim * 8,
        ]
        bottleneck_channels = encoder_channels[-1]
        attention_heads = _resolve_attention_heads(bottleneck_channels, transformer_heads)
        feedforward_dim = int(math.ceil(bottleneck_channels * transformer_mlp_ratio))

        self.stem = ConvBlock(in_channels, encoder_channels[0])
        self.encoder_stage2 = DownsampleBlock(encoder_channels[0], encoder_channels[1])
        self.encoder_stage3 = DownsampleBlock(encoder_channels[1], encoder_channels[2])
        self.encoder_stage4 = DownsampleBlock(encoder_channels[2], encoder_channels[3])
        self.bottleneck = DownsampleBlock(encoder_channels[3], bottleneck_channels)

        self.position_embedding = InterpolatedPositionEmbedding(bottleneck_channels)
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=bottleneck_channels,
            nhead=attention_heads,
            dim_feedforward=feedforward_dim,
            dropout=transformer_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(transformer_layer, num_layers=transformer_layers)
        self.bottleneck_norm = nn.LayerNorm(bottleneck_channels)

        self.decoder_stage4 = UpsampleFuseBlock(
            in_channels=bottleneck_channels,
            skip_channels=encoder_channels[3],
            out_channels=encoder_channels[3],
        )
        self.decoder_stage3 = UpsampleFuseBlock(
            in_channels=encoder_channels[3],
            skip_channels=encoder_channels[2],
            out_channels=encoder_channels[2],
        )
        self.decoder_stage2 = UpsampleFuseBlock(
            in_channels=encoder_channels[2],
            skip_channels=encoder_channels[1],
            out_channels=encoder_channels[1],
        )
        self.decoder_stage1 = UpsampleFuseBlock(
            in_channels=encoder_channels[1],
            skip_channels=encoder_channels[0],
            out_channels=encoder_channels[0],
        )

        self.segmentation_head = nn.Conv2d(encoder_channels[0], num_classes, kernel_size=1)

    def _apply_transformer(self, bottleneck_features: Tensor) -> Tensor:
        batch_size, channels, height, width = bottleneck_features.shape
        tokens = bottleneck_features.flatten(2).transpose(1, 2)
        tokens = self.transformer(tokens)
        tokens = self.bottleneck_norm(tokens)
        return tokens.transpose(1, 2).reshape(batch_size, channels, height, width)

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        skip1 = self.stem(image)
        skip2 = self.encoder_stage2(skip1)
        skip3 = self.encoder_stage3(skip2)
        skip4 = self.encoder_stage4(skip3)
        bottleneck = self.bottleneck(skip4)

        bottleneck = self.position_embedding(bottleneck)
        bottleneck = self._apply_transformer(bottleneck)

        decoded = self.decoder_stage4(bottleneck, skip4)
        decoded = self.decoder_stage3(decoded, skip3)
        decoded = self.decoder_stage2(decoded, skip2)
        decoded = self.decoder_stage1(decoded, skip1)

        logits = self.segmentation_head(decoded)
        if logits.shape[-2:] != image.shape[-2:]:
            logits = F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)

        return self.package_output(
            logits=logits,
            mask_probabilities=torch.sigmoid(logits),
        )
