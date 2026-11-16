from __future__ import annotations

from pathlib import Path
from typing import Sequence
from uuid import uuid4

import torch
from PIL import Image
from torchvision.transforms import functional as TF
from datasets.transforms import binarize_mask

DEFAULT_BACKGROUND_COLOR = (255, 255, 255)
DEFAULT_OVERLAY_COLOR = (255, 0, 0)


def normalize_rgb_color(
    color: Sequence[int] | torch.Tensor | None,
    default: tuple[int, int, int] = DEFAULT_BACKGROUND_COLOR,
) -> tuple[int, int, int]:
    if color is None:
        return default

    if torch.is_tensor(color):
        values = color.detach().cpu().flatten().tolist()
    else:
        values = list(color)

    if len(values) != 3:
        raise ValueError("RGB color configuration must contain exactly three values.")

    normalized: list[int] = []
    for value in values:
        normalized.append(max(0, min(255, int(round(float(value))))))
    return tuple(normalized)


def sanitize_image_id(image_id: str) -> str:
    sanitized = "".join(character if character.isalnum() or character in {"-", "_"} else "_" for character in image_id)
    return sanitized or "sample"


def resize_rgb_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    height, width = int(size[0]), int(size[1])
    return image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)


def build_binary_mask_image(
    mask: torch.Tensor | Image.Image,
    *,
    size: tuple[int, int] | None = None,
    threshold: float = 0.5,
) -> Image.Image:
    if isinstance(mask, Image.Image):
        mask_image = mask.convert("L")
    elif torch.is_tensor(mask):
        mask_tensor = mask.detach().cpu()
        if mask_tensor.dim() == 4:
            if mask_tensor.shape[0] != 1:
                raise ValueError("Only one mask at a time is supported for visualization.")
            mask_tensor = mask_tensor.squeeze(0)
        if mask_tensor.dim() == 3:
            if mask_tensor.shape[0] == 1:
                mask_tensor = mask_tensor.squeeze(0)
            elif mask_tensor.shape[-1] == 1:
                mask_tensor = mask_tensor.squeeze(-1)
            else:
                raise ValueError("Mask tensor must have a single channel for visualization.")
        if mask_tensor.dim() != 2:
            raise ValueError("Mask tensor must be 2D after squeezing channel dimensions.")

        mask_tensor = mask_tensor.float()
        pivot = threshold if float(mask_tensor.max().item()) <= 1.0 else 127.0
        mask_tensor = (mask_tensor >= pivot).to(dtype=torch.uint8) * 255
        mask_image = TF.to_pil_image(mask_tensor, mode="L")
    else:
        raise TypeError(f"Unsupported mask type: {type(mask)!r}")

    if size is not None and mask_image.size != (int(size[0]), int(size[1])):
        mask_image = mask_image.resize((int(size[0]), int(size[1])), Image.Resampling.NEAREST)

    return binarize_mask(mask_image)


def build_overlay_image(
    original_image: Image.Image,
    predicted_mask: torch.Tensor | Image.Image,
    *,
    overlay_color: Sequence[int] | torch.Tensor | None = None,
    alpha: float = 0.4,
) -> Image.Image:
    base_image = original_image.convert("RGB")
    overlay_rgb = normalize_rgb_color(overlay_color, default=DEFAULT_OVERLAY_COLOR)
    binary_mask = build_binary_mask_image(predicted_mask, size=base_image.size)
    overlay_alpha = max(0.0, min(1.0, float(alpha)))
    alpha_mask = binary_mask.point(lambda value: int(round(255 * overlay_alpha)) if value > 0 else 0, mode="L")

    composite_base = base_image.convert("RGBA")
    overlay = Image.new("RGBA", base_image.size, overlay_rgb + (0,))
    overlay.putalpha(alpha_mask)
    return Image.alpha_composite(composite_base, overlay).convert("RGB")


def build_roi_emphasis_image(
    original_image: Image.Image,
    predicted_mask: torch.Tensor | Image.Image,
    *,
    background_color: Sequence[int] | torch.Tensor | None = None,
) -> Image.Image:
    base_image = original_image.convert("RGB")
    background_rgb = normalize_rgb_color(background_color, default=DEFAULT_BACKGROUND_COLOR)
    background = Image.new("RGB", base_image.size, background_rgb)
    binary_mask = build_binary_mask_image(predicted_mask, size=base_image.size)
    return Image.composite(base_image, background, binary_mask)


def save_segmentation_visualizations(
    *,
    original_image: Image.Image,
    predicted_mask: torch.Tensor | Image.Image,
    output_dir: str | Path,
    image_id: str,
    save_original: bool = True,
    save_mask: bool = True,
    save_overlay: bool = True,
    save_roi_emphasis: bool = True,
    overlay_alpha: float = 0.4,
    overlay_color: Sequence[int] | torch.Tensor | None = None,
    background_color: Sequence[int] | torch.Tensor | None = None,
    stable_filenames: bool = True,
) -> dict[str, str]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    file_stem = sanitize_image_id(image_id)
    if not stable_filenames:
        file_stem = f"{file_stem}_{uuid4().hex[:8]}"

    base_image = original_image.convert("RGB")
    binary_mask = build_binary_mask_image(predicted_mask, size=base_image.size)
    overlay_image = build_overlay_image(
        base_image,
        binary_mask,
        overlay_color=overlay_color,
        alpha=overlay_alpha,
    )
    roi_emphasis_image = build_roi_emphasis_image(
        base_image,
        binary_mask,
        background_color=background_color,
    )

    saved_paths: dict[str, str] = {}
    assets = (
        ("original", save_original, base_image),
        ("predicted_mask", save_mask, binary_mask),
        ("overlay", save_overlay, overlay_image),
        ("roi_emphasis", save_roi_emphasis, roi_emphasis_image),
    )

    for folder_name, enabled, image in assets:
        if not enabled:
            continue
        asset_dir = output_root / folder_name
        asset_dir.mkdir(parents=True, exist_ok=True)
        asset_path = asset_dir / f"{file_stem}.png"
        image.save(asset_path)
        saved_paths[folder_name] = str(asset_path)

    return saved_paths


__all__ = [
    "DEFAULT_BACKGROUND_COLOR",
    "DEFAULT_OVERLAY_COLOR",
    "normalize_rgb_color",
    "sanitize_image_id",
    "resize_rgb_image",
    "build_binary_mask_image",
    "build_overlay_image",
    "build_roi_emphasis_image",
    "save_segmentation_visualizations",
]
