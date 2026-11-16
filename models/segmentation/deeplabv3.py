from __future__ import annotations

from .base import SegmentationModelSkeleton


class DeepLabV3(SegmentationModelSkeleton):
    def __init__(self, **kwargs) -> None:
        super().__init__(model_name="deeplabv3", **kwargs)
