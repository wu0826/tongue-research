from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torchvision.models import vit_b_16

_DEFAULT_VIT_B16_WEIGHTS = "vit_b_16-c867db91.pth"


def _resolve_vit_head_features(heads: nn.Module) -> int:
    head = getattr(heads, "head", None)
    if isinstance(head, nn.Linear):
        return int(head.in_features)

    if isinstance(heads, nn.Sequential):
        for module in reversed(heads):
            if isinstance(module, nn.Linear):
                return int(module.in_features)

    raise TypeError("Could not infer torchvision ViT head feature dimension.")


class ViTB16Backbone(nn.Module):
    """torchvision ViT-B/16 backbone for original-image classification."""

    def __init__(
        self,
        in_channels: int = 3,
        feature_dim: int = 128,
        hidden_dim: int = 32,
        pretrained: bool = False,
        pretrained_weights_path: str | Path | None = None,
        image_size: int = 224,
    ) -> None:
        super().__init__()
        _ = hidden_dim
        if in_channels != 3:
            raise ValueError("torchvision vit_b_16 requires RGB input with in_channels=3.")
        if image_size != 224:
            raise ValueError("torchvision vit_b_16 baseline expects image_size=224.")

        self.model_name = "vit_b_16"
        self.in_channels = in_channels
        self.feature_dim = feature_dim
        self.requested_pretrained = bool(pretrained)
        self.used_pretrained = False
        self.pretrained_weights_path: str | None = None
        self.fallback_reason: str | None = None

        self.vit = vit_b_16(weights=None)
        if self.requested_pretrained:
            resolved_weights_path = self._resolve_pretrained_weights_path(pretrained_weights_path)
            self._load_pretrained_weights(resolved_weights_path)

        vit_feature_dim = _resolve_vit_head_features(self.vit.heads)
        self.vit.heads = nn.Identity()
        self.projection = nn.Linear(vit_feature_dim, feature_dim)

    def _resolve_pretrained_weights_path(
        self,
        pretrained_weights_path: str | Path | None,
    ) -> Path:
        if pretrained_weights_path:
            path = Path(pretrained_weights_path).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            if not path.exists():
                self.fallback_reason = f"pretrained_weights_path not found: {path}"
                raise FileNotFoundError(self.fallback_reason)
            self.pretrained_weights_path = str(path)
            return path

        cache_path = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / _DEFAULT_VIT_B16_WEIGHTS
        if not cache_path.exists():
            self.fallback_reason = (
                "pretrained=true but no local ViT-B/16 weights were found. "
                f"Expected cache file: {cache_path}. "
                "Set classification.pretrained_weights_path to a local .pth file."
            )
            raise FileNotFoundError(self.fallback_reason)

        self.pretrained_weights_path = str(cache_path)
        return cache_path

    def _load_pretrained_weights(self, weights_path: Path) -> None:
        try:
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(weights_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Unsupported pretrained checkpoint format: {weights_path}")

        load_result = self.vit.load_state_dict(checkpoint, strict=True)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise RuntimeError(
                "Unexpected ViT pretrained load result: "
                f"missing={load_result.missing_keys}, unexpected={load_result.unexpected_keys}"
            )
        self.used_pretrained = True

    def forward_features(self, image: Tensor) -> Tensor:
        return self.projection(self.vit(image))

    def forward(self, image: Tensor) -> Tensor:
        return self.forward_features(image)

    def describe(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "in_channels": self.in_channels,
            "feature_dim": self.feature_dim,
            "requested_pretrained": self.requested_pretrained,
            "used_pretrained": self.used_pretrained,
            "pretrained_weights_path": self.pretrained_weights_path,
            "fallback_reason": self.fallback_reason,
            "source": "torchvision.models.vit_b_16",
        }


ViTBackbone = ViTB16Backbone
