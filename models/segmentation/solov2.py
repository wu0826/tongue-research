from __future__ import annotations

from .base import SegmentationModelSkeleton


class SOLOv2(SegmentationModelSkeleton):
    def __init__(self, **kwargs) -> None:
        super().__init__(model_name="solov2", **kwargs)
