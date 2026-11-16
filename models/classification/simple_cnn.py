from __future__ import annotations

from .base import ClassificationBackboneSkeleton


class SimpleCNNBackbone(ClassificationBackboneSkeleton):
    """Small CNN baseline used before real planned backbones are implemented."""

    def __init__(self, **kwargs) -> None:
        super().__init__(model_name="simple_cnn", **kwargs)
