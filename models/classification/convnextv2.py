from __future__ import annotations

from .base import ClassificationBackboneSkeleton


class ConvNeXtV2Backbone(ClassificationBackboneSkeleton):
    def __init__(self, **kwargs) -> None:
        super().__init__(model_name="convnextv2", **kwargs)
