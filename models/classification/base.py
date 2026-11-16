from __future__ import annotations

from typing import Any

import torch.nn.functional as F
from torch import Tensor, nn

from ..feature_preparation import prepare_features
from ..mask_adapter import MaskAdapter
from ..mask_guided_module import MaskGuidedModule
from ..mtl_head import MTLHead


def _align_mask_to_image(mask: Tensor | None, image: Tensor) -> Tensor | None:
    if mask is None:
        return None

    if mask.dim() == 3:
        mask = mask.unsqueeze(1)

    mask = mask.float()
    if mask.shape[-2:] != image.shape[-2:]:
        mask = F.interpolate(mask, size=image.shape[-2:], mode="nearest")

    if mask.shape[1] == 1 and image.shape[1] != 1:
        mask = mask.expand(-1, image.shape[1], -1, -1)

    return mask


class ClassificationBackboneSkeleton(nn.Module):
    """Minimal visual encoder skeleton used to align backbone modules with the plan."""

    def __init__(
        self,
        model_name: str,
        in_channels: int = 3,
        feature_dim: int = 128,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.in_channels = in_channels
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(hidden_dim * 2),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = nn.Linear(hidden_dim * 2, feature_dim)

    def forward_features(self, image: Tensor) -> Tensor:
        encoded = self.encoder(image)
        pooled = self.pool(encoded).flatten(1)
        return self.projection(pooled)

    def forward(self, image: Tensor) -> Tensor:
        return self.forward_features(image)

    def describe(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "in_channels": self.in_channels,
            "feature_dim": self.feature_dim,
            "hidden_dim": self.hidden_dim,
            "status": "skeleton",
        }


class MTLClassifier(nn.Module):
    """Backbone + MTL head wrapper with optional mask-guided and mask-adapter hooks."""

    def __init__(
        self,
        backbone: ClassificationBackboneSkeleton,
        num_constitution_classes: int = 1,
        num_feature_labels: int = 1,
        feature_mode: str = "original",
        use_mask_guided: bool = False,
        use_mask_adapter: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_mode = feature_mode
        self.use_mask_guided = use_mask_guided or feature_mode == "mask_guided"
        self.use_mask_adapter = use_mask_adapter or feature_mode == "mask_adapter"
        self.mask_guided_module = MaskGuidedModule() if self.use_mask_guided else None
        self.mask_adapter = MaskAdapter(backbone.feature_dim) if self.use_mask_adapter else None
        self.head = MTLHead(
            in_features=backbone.feature_dim,
            num_constitution_classes=num_constitution_classes,
            num_feature_labels=num_feature_labels,
        )

    def forward(
        self,
        image: Tensor,
        mask: Tensor | None = None,
        label: Tensor | None = None,
        image_id: list[str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Tensor | str]:
        sample = prepare_features(
            {
                "image": image,
                "mask": mask,
                "label": label,
                "image_id": image_id,
                "meta": meta or {},
            },
            mode=self.feature_mode,
        )
        image_tensor = sample["image"]
        if image_tensor is None:
            raise ValueError("image tensor is required for classification forward().")

        mask_tensor = _align_mask_to_image(sample.get("mask"), image_tensor)

        if self.feature_mode == "segmented" and mask_tensor is not None:
            image_tensor = image_tensor * mask_tensor

        if self.mask_guided_module is not None:
            image_tensor = self.mask_guided_module(image_tensor, mask_tensor)

        features = self.backbone.forward_features(image_tensor)
        if self.mask_adapter is not None:
            features = self.mask_adapter(features, mask_tensor)

        outputs = self.head(features)
        outputs["features"] = features
        outputs["backbone_name"] = self.backbone.model_name
        outputs["feature_mode"] = self.feature_mode
        return outputs
