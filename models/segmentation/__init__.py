from __future__ import annotations

from typing import Any

from .base import SegmentationModelSkeleton
from .deeplabv3 import DeepLabV3
from .mask_rcnn import MaskRCNN
from .segformer import SegFormer
from .solov2 import SOLOv2
from .transunet import TransUNet
from .yolov11_seg import YOLOv11Seg

SEGMENTATION_MODEL_REGISTRY = {
    "transunet": TransUNet,
    "deeplabv3": DeepLabV3,
    "segformer": SegFormer,
    "yolov11_seg": YOLOv11Seg,
    "mask_rcnn": MaskRCNN,
    "mask_r_cnn": MaskRCNN,
    "solov2": SOLOv2,
}


def normalize_segmentation_model_name(model_name: str) -> str:
    return model_name.lower().replace("-", "_").replace(" ", "_")


def build_segmentation_model(model_name: str, **kwargs: Any) -> SegmentationModelSkeleton:
    normalized_name = normalize_segmentation_model_name(model_name)
    if normalized_name not in SEGMENTATION_MODEL_REGISTRY:
        raise ValueError(f"Unsupported segmentation model: {model_name}")
    return SEGMENTATION_MODEL_REGISTRY[normalized_name](**kwargs)


__all__ = [
    "SegmentationModelSkeleton",
    "TransUNet",
    "DeepLabV3",
    "SegFormer",
    "YOLOv11Seg",
    "MaskRCNN",
    "SOLOv2",
    "SEGMENTATION_MODEL_REGISTRY",
    "build_segmentation_model",
]
