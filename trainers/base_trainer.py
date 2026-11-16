from __future__ import annotations

from pathlib import Path
from typing import Any
import random
import torch


class BaseTrainer:
    """Shared trainer interface for future segmentation and classification trainers."""

    def __init__(self, config: dict[str, Any], output_dir: str | Path = "outputs") -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        threads = config.get("runtime", {}).get("torch_num_threads")
        if threads is not None:
            if int(threads) < 1:
                raise ValueError("runtime.torch_num_threads must be positive")
            # Apply before CPU weight initialization, even when training on CUDA.
            torch.set_num_threads(int(threads))
        # Seed before subclasses construct weights, not only when fit() starts.
        seed = int(config.get("project", {}).get("seed", 42))
        random.seed(seed)
        torch.manual_seed(seed)

    def fit(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("fit() should be implemented by a concrete trainer.")

    def validate(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError("validate() should be implemented by a concrete trainer.")

    def checkpoint_path(self, filename: str) -> Path:
        return self.output_dir / filename
