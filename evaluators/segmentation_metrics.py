from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def _ensure_mask_tensor(mask: Any) -> Tensor:
    tensor = mask if isinstance(mask, Tensor) else torch.as_tensor(mask)
    tensor = tensor.detach().float()
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.dim() == 3:
        tensor = tensor.unsqueeze(1)
    if tensor.dim() != 4:
        raise ValueError("Binary masks must have shape HxW, NxHxW or Nx1xHxW")
    return tensor


def summarize_segmentation_metrics(
    pred_mask: Any = None,
    target_mask: Any = None,
    threshold: float = 0.5,
    eps: float = 1e-6,
    *,
    from_logits: bool = False,
) -> dict[str, Any]:
    if pred_mask is None or target_mask is None:
        return {
            "status": "missing_inputs",
            "supported_metrics": ["IoU", "mIoU", "Dice", "Pixel Accuracy"],
            "has_prediction": pred_mask is not None,
            "has_target": target_mask is not None,
        }

    prediction = _ensure_mask_tensor(pred_mask)
    target = _ensure_mask_tensor(target_mask)

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction and target shapes must match. Got {tuple(prediction.shape)} and {tuple(target.shape)}."
        )

    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Prediction and target must contain finite values")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if from_logits:
        prediction = torch.sigmoid(prediction)
    elif prediction.min().item() < 0.0 or prediction.max().item() > 1.0:
        raise ValueError("Probability input must be in [0, 1]; use from_logits=True for logits")
    if not ((target == 0) | (target == 1)).all():
        raise ValueError("Target mask must be binary 0/1")

    prediction_binary = prediction >= threshold
    target_binary = target >= 0.5
    reduce_dims = tuple(range(1, prediction_binary.dim()))

    intersection = (prediction_binary & target_binary).sum(dim=reduce_dims).float()
    union = (prediction_binary | target_binary).sum(dim=reduce_dims).float()
    prediction_area = prediction_binary.sum(dim=reduce_dims).float()
    target_area = target_binary.sum(dim=reduce_dims).float()

    iou = (intersection + eps) / (union + eps)
    background_intersection = (~prediction_binary & ~target_binary).sum(dim=reduce_dims).float()
    background_union = (~prediction_binary | ~target_binary).sum(dim=reduce_dims).float()
    background_iou = (background_intersection + eps) / (background_union + eps)
    dice = (2.0 * intersection + eps) / (prediction_area + target_area + eps)
    pixel_accuracy = (prediction_binary == target_binary).float().mean(dim=reduce_dims)

    return {
        "status": "computed",
        "iou": float(iou.mean().item()),
        "miou": float(((iou + background_iou) / 2).mean().item()),
        "dice": float(dice.mean().item()),
        "pixel_accuracy": float(pixel_accuracy.mean().item()),
        "num_samples": int(prediction.shape[0]),
    }
