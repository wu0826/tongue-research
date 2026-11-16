from __future__ import annotations

from .base import ClassificationBackboneSkeleton


class TongueNetBackbone(ClassificationBackboneSkeleton):
    def __init__(self, **kwargs) -> None:
        super().__init__(model_name="tonguenet", **kwargs)
