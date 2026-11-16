from __future__ import annotations

from .base import SegmentationModelSkeleton


class MaskRCNN(SegmentationModelSkeleton):
    def __init__(self, **kwargs) -> None:
        super().__init__(model_name="mask_rcnn", **kwargs)
