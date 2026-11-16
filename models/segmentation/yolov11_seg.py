from __future__ import annotations

from .base import SegmentationModelSkeleton


class YOLOv11Seg(SegmentationModelSkeleton):
    def __init__(self, **kwargs) -> None:
        super().__init__(model_name="yolov11_seg", **kwargs)
