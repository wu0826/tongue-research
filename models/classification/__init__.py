from __future__ import annotations

from typing import Any

from .base import ClassificationBackboneSkeleton, MTLClassifier
from .convnextv2 import ConvNeXtV2Backbone
from .efficientnetv2 import EfficientNetV2Backbone
from .simple_cnn import SimpleCNNBackbone
from .tonguenet import TongueNetBackbone
from .vit import ViTB16Backbone, ViTBackbone
from .torchvision_backbones import ResNet50Backbone, EfficientNetV2SBackbone, ConvNeXtTinyBackbone

CLASSIFICATION_BACKBONE_REGISTRY = {
    "simple_cnn": SimpleCNNBackbone,
    "vit_b_16": ViTB16Backbone,
    "tonguenet": TongueNetBackbone,
    "convnextv2": ConvNeXtV2Backbone,
    "efficientnetv2": EfficientNetV2Backbone,
    "resnet50": ResNet50Backbone,
    "efficientnet_v2_s": EfficientNetV2SBackbone,
    "convnext_tiny": ConvNeXtTinyBackbone,
}


def normalize_backbone_name(backbone_name: str) -> str:
    return backbone_name.lower().replace("-", "_").replace(" ", "_")


def build_classification_model(backbone_name: str, **kwargs: Any) -> MTLClassifier:
    normalized_name = normalize_backbone_name(backbone_name)
    if normalized_name not in CLASSIFICATION_BACKBONE_REGISTRY:
        raise ValueError(f"Unsupported classification backbone: {backbone_name}")

    backbone_kwargs = {
        "in_channels": kwargs.pop("in_channels", 3),
        "feature_dim": kwargs.pop("feature_dim", 128),
        "hidden_dim": kwargs.pop("hidden_dim", 32),
    }
    if normalized_name in {"vit_b_16", "resnet50", "efficientnet_v2_s", "convnext_tiny"}:
        backbone_kwargs["pretrained"] = kwargs.pop("pretrained", False)
        backbone_kwargs["pretrained_weights_path"] = kwargs.pop("pretrained_weights_path", None)
        backbone_kwargs["image_size"] = kwargs.pop("image_size", 224)
    else:
        kwargs.pop("pretrained", None)
        kwargs.pop("pretrained_weights_path", None)
        kwargs.pop("image_size", None)

    backbone = CLASSIFICATION_BACKBONE_REGISTRY[normalized_name](**backbone_kwargs)

    return MTLClassifier(
        backbone=backbone,
        num_constitution_classes=kwargs.pop("num_constitution_classes", 1),
        num_feature_labels=kwargs.pop("num_feature_labels", 1),
        feature_mode=kwargs.pop("feature_mode", "original"),
        use_mask_guided=kwargs.pop("use_mask_guided", False),
        use_mask_adapter=kwargs.pop("use_mask_adapter", False),
    )


__all__ = [
    "ClassificationBackboneSkeleton",
    "MTLClassifier",
    "SimpleCNNBackbone",
    "ViTB16Backbone",
    "ViTBackbone",
    "TongueNetBackbone",
    "ConvNeXtV2Backbone",
    "EfficientNetV2Backbone",
    "ResNet50Backbone",
    "EfficientNetV2SBackbone",
    "ConvNeXtTinyBackbone",
    "CLASSIFICATION_BACKBONE_REGISTRY",
    "build_classification_model",
]
