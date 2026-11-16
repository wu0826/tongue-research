from __future__ import annotations

from typing import Any

SUPPORTED_FEATURE_MODES = {"original", "segmented", "mask_guided", "mask_adapter"}


def prepare_features(sample: dict[str, Any], mode: str = "original") -> dict[str, Any]:
    """Keep the interface stable before real feature modules are added."""

    if mode not in SUPPORTED_FEATURE_MODES:
        raise ValueError(f"Unsupported feature mode: {mode}")

    return {
        "mode": mode,
        "image": sample.get("image"),
        "mask": sample.get("mask"),
        "label": sample.get("label"),
        "image_id": sample.get("image_id"),
        "meta": dict(sample.get("meta", {})),
    }
