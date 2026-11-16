from __future__ import annotations

from .base import SegmentationModelSkeleton


class SegFormer(SegmentationModelSkeleton):
    def __init__(self, **kwargs) -> None:
        super().__init__(model_name="segformer", **kwargs)
