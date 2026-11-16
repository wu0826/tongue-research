from __future__ import annotations

import random
import hashlib
import json
from typing import Any

import torch
from PIL import Image, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

from .image_preprocessing import ImagePreprocessor

SampleDict = dict[str, Any]


def preprocessing_digest(config: dict[str, Any]) -> str:
    payload = {"version": 2, "preprocessing": config.get("preprocessing", {})}
    processor = ImagePreprocessor(config.get("preprocessing", {}))
    from .instance_augmentation import instaboost_settings
    instance_settings = instaboost_settings(config.get("preprocessing", {}))
    if processor.enabled or instance_settings['enabled']:
        from importlib.metadata import version
        import cv2
        payload.update(version=3, image_processing_contract=1,
                       opencv_version=cv2.__version__)
        if instance_settings['enabled']:
            payload.update(instaboostfast_version=version('instaboostfast'),
                           pycocotools_version=version('pycocotools'))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def binarize_mask(mask: Image.Image, threshold: int = 128, *, invert: bool = False) -> Image.Image:
    """Support 0/1 masks and threshold grayscale labels before spatial transforms."""
    mask = mask.convert("L")
    pivot = 1 if mask.getextrema()[1] <= 1 else threshold
    binary = mask.point(lambda value: 255 if value >= pivot else 0)
    return ImageOps.invert(binary) if invert else binary


def restore_mask_to_original(mask: torch.Tensor, spatial: dict[str, Any]) -> torch.Tensor:
    """Undo inference letterboxing before exporting masks and ROI overlays."""
    if spatial["resize_mode"] == "letterbox":
        left, top, _, _ = spatial["padding"]
        height, width = spatial["resized_size"]
        mask = mask[..., top:top + height, left:left + width]
    return TF.resize(mask, spatial["original_size"], interpolation=InterpolationMode.NEAREST)


class BasicImageMaskTransform:
    """Resize image/mask pairs and convert them into training-ready tensors."""

    def __init__(
        self,
        image_size: tuple[int, int] = (224, 224),
        normalize: bool = False,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        augment: bool = False,
        horizontal_flip_probability: float = 0.0,
        rotation_degrees: float = 0.0,
        color_jitter: dict[str, float] | None = None,
        resize_mode: str = "stretch",
        mask_threshold: int = 128,
        rotation_expand: bool = True,
        invert_mask_ids: tuple[str, ...] = (),
        image_preprocessor: ImagePreprocessor | None = None,
        instance_augmentation: Any | None = None,
    ) -> None:
        self.image_size = image_size
        self.image_preprocessor = image_preprocessor or ImagePreprocessor({})
        self.instance_augmentation = instance_augmentation
        if resize_mode not in {"stretch", "letterbox"}:
            raise ValueError("resize_mode must be stretch or letterbox")
        if min(image_size) <= 0 or not 1 <= mask_threshold <= 255:
            raise ValueError("image_size must be positive and mask_threshold must be in [1, 255]")
        self.resize_mode = resize_mode
        self.mask_threshold = mask_threshold
        self.rotation_expand = rotation_expand
        self.invert_mask_ids = frozenset(invert_mask_ids)
        self.normalize = normalize
        self.mean = mean
        self.std = std
        self.augment = augment
        self.horizontal_flip_probability = horizontal_flip_probability
        self.rotation_degrees = rotation_degrees
        self.color_jitter_config = dict(color_jitter or {})
        self.color_jitter = (
            ColorJitter(
                brightness=float(self.color_jitter_config.get("brightness", 0.0)),
                contrast=float(self.color_jitter_config.get("contrast", 0.0)),
                saturation=float(self.color_jitter_config.get("saturation", 0.0)),
                hue=float(self.color_jitter_config.get("hue", 0.0)),
            )
            if self.augment and self.color_jitter_config
            else None
        )

    def __call__(self, sample: SampleDict) -> SampleDict:
        transformed_sample = dict(sample)
        image = sample.get("image")
        mask = sample.get("mask")

        if image is not None:
            image = self._ensure_pil_image(image).convert("RGB")
            original_size = [image.height, image.width]
            mask = binarize_mask(
                self._ensure_pil_image(mask), self.mask_threshold,
                invert=sample.get("image_id") in self.invert_mask_ids,
            ) if mask is not None else None
            if mask is not None and image.size != mask.size:
                raise ValueError("Source image and mask sizes must match")
            image = self.image_preprocessor(image)
            if self.instance_augmentation is not None:
                image, mask, instance_status = self.instance_augmentation(image, mask, sample)
                transformed_sample['instance_augmentation'] = instance_status
            image, mask = self._apply_train_augmentations(image, mask)
            image, mask, spatial = self._resize_pair(image, mask)
            spatial["original_size"] = original_size
            transformed_sample["spatial"] = spatial
            transformed_sample["image"] = self._transform_image(image)

        if mask is not None:
            transformed_sample["mask"] = self._transform_mask(mask)

        image_tensor = transformed_sample.get("image")
        mask_tensor = transformed_sample.get("mask")
        if image_tensor is not None and mask_tensor is not None:
            if image_tensor.shape[-2:] != mask_tensor.shape[-2:]:
                raise ValueError("Transformed image and mask shapes must match for segmentation.")

        return transformed_sample

    def _resize_pair(self, image: Image.Image, mask: Image.Image | None):
        height, width = self.image_size
        source_size = [image.height, image.width]
        if self.resize_mode == "letterbox":
            scale = min(width / image.width, height / image.height)
            resized_width = max(1, min(width, round(image.width * scale)))
            resized_height = max(1, min(height, round(image.height * scale)))
        else:
            resized_width, resized_height = width, height
        left = (width - resized_width) // 2
        top = (height - resized_height) // 2
        padding = [left, top, width - resized_width - left, height - resized_height - top]
        image = TF.resize(image, [resized_height, resized_width],
                          interpolation=InterpolationMode.BILINEAR, antialias=True)
        image = TF.pad(image, padding, fill=0)
        if mask is not None:
            mask = TF.resize(mask, [resized_height, resized_width], interpolation=InterpolationMode.NEAREST)
            mask = TF.pad(mask, padding, fill=0)
        return image, mask, {"resize_mode": self.resize_mode, "source_size": source_size,
                             "resized_size": [resized_height, resized_width], "padding": padding}

    def _transform_image(self, image: Image.Image | torch.Tensor) -> torch.Tensor:
        image = self._ensure_pil_image(image)
        image = TF.resize(
            image,
            self.image_size,
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        image_tensor = TF.convert_image_dtype(TF.pil_to_tensor(image), torch.float32)
        if self.normalize:
            image_tensor = TF.normalize(image_tensor, mean=self.mean, std=self.std)
        return image_tensor

    def _transform_mask(self, mask: Image.Image | torch.Tensor) -> torch.Tensor:
        mask = binarize_mask(self._ensure_pil_image(mask), self.mask_threshold)
        mask = TF.resize(mask, self.image_size, interpolation=InterpolationMode.NEAREST)
        mask_tensor = TF.pil_to_tensor(mask)
        return (mask_tensor >= 128).to(dtype=torch.float32)

    def _apply_train_augmentations(
        self,
        image: Image.Image,
        mask: Image.Image | None,
    ) -> tuple[Image.Image, Image.Image | None]:
        if not self.augment:
            return image, mask

        if self.horizontal_flip_probability > 0.0:
            if random.random() < self.horizontal_flip_probability:
                image = TF.hflip(image)
                mask = TF.hflip(mask) if mask is not None else None

        if self.rotation_degrees > 0.0:
            angle = random.uniform(-self.rotation_degrees, self.rotation_degrees)
            image = TF.rotate(
                image,
                angle,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
                expand=self.rotation_expand,
            )
            if mask is not None:
                mask = TF.rotate(
                    mask,
                    angle,
                    interpolation=InterpolationMode.NEAREST,
                    fill=0,
                    expand=self.rotation_expand,
                )

        if self.color_jitter is not None:
            image = self.color_jitter(image)

        return image, mask

    def describe(self) -> dict[str, Any]:
        return {
            "image_size": list(self.image_size),
            "resize_mode": self.resize_mode,
            "mask_threshold": self.mask_threshold,
            "invert_mask_ids": sorted(self.invert_mask_ids),
            "rotation_expand": self.rotation_expand,
            "normalize": self.normalize,
            "mean": list(self.mean),
            "std": list(self.std),
            "augment": self.augment,
            "horizontal_flip_probability": self.horizontal_flip_probability,
            "rotation_degrees": self.rotation_degrees,
            "color_jitter": self.color_jitter_config,
            "image_preprocessing": self.image_preprocessor.describe(),
            "instaboost": self.instance_augmentation.describe() if self.instance_augmentation else {'enabled': False},
        }

    @staticmethod
    def _ensure_pil_image(value: Image.Image | torch.Tensor) -> Image.Image:
        if isinstance(value, Image.Image):
            return value
        if torch.is_tensor(value):
            return TF.to_pil_image(value)
        raise TypeError(f"Unsupported sample type for transform: {type(value)!r}")


def build_basic_transform(
    config: dict[str, Any] | None = None,
    *,
    training: bool = False,
    task: str | None = None,
) -> BasicImageMaskTransform:
    config = config or {}
    preprocessing_config = config.get("preprocessing", config)
    image_size = preprocessing_config.get("image_size", config.get("image_size", [224, 224]))
    normalize = bool(preprocessing_config.get("normalize", False))
    augmentation_config = preprocessing_config.get("augmentations", {}) or {}

    mean = tuple(preprocessing_config.get("mean", [0.5, 0.5, 0.5]))
    std = tuple(preprocessing_config.get("std", [0.5, 0.5, 0.5]))

    image_preprocessor = ImagePreprocessor(preprocessing_config)
    from .instance_augmentation import InstaBoostAugmentation, instaboost_settings
    instance_settings = instaboost_settings(preprocessing_config)
    if instance_settings['enabled'] and task != 'segmentation':
        raise ValueError('InstaBoost is restricted to explicitly selected segmentation tasks')
    instance_augmentation = InstaBoostAugmentation(instance_settings) if training and instance_settings['enabled'] else None
    classification = config.get("classification", {})
    if classification.get("backbone_name") == "vit_b_16" and classification.get("pretrained", False):
        if (not normalize or mean != (0.485, 0.456, 0.406)
                or std != (0.229, 0.224, 0.225) or list(image_size) != [224, 224]):
            raise ValueError("Pretrained ViT-B/16 requires RGB 224x224 and ImageNet normalization")

    if len(image_size) != 2:
        raise ValueError("image_size must contain exactly two values: [height, width].")

    return BasicImageMaskTransform(
        image_size=(int(image_size[0]), int(image_size[1])),
        image_preprocessor=image_preprocessor,
        instance_augmentation=instance_augmentation,
        resize_mode=preprocessing_config.get("resize_mode", "stretch"),
        mask_threshold=int(preprocessing_config.get("mask_threshold", 128)),
        invert_mask_ids=tuple(preprocessing_config.get("invert_mask_ids", [])),
        rotation_expand=bool(augmentation_config.get("rotation_expand", True)),
        normalize=normalize,
        mean=(float(mean[0]), float(mean[1]), float(mean[2])),
        std=(float(std[0]), float(std[1]), float(std[2])),
        augment=training,
        horizontal_flip_probability=(
            0.5 if training and bool(augmentation_config.get("flip", False)) else 0.0
        ),
        rotation_degrees=(
            float(augmentation_config.get("rotation_degrees", 0.0)) if training else 0.0
        ),
        color_jitter=(
            augmentation_config.get("color_jitter", {}) if training else {}
        ),
    )
