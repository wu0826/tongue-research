from __future__ import annotations

from .base import ClassificationBackboneSkeleton


class EfficientNetV2Backbone(ClassificationBackboneSkeleton):
    def __init__(self, **kwargs) -> None:
        super().__init__(model_name="efficientnetv2", **kwargs)
