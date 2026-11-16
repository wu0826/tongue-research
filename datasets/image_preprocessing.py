"""Optional deterministic image processing before augmentation and letterboxing.

NLM: Buades, Coll, Morel (2011), doi:10.5201/ipol.2011.bcm_nlm.
CLAHE: Zuiderveld (1994), doi:10.1016/B978-0-12-336156-1.50061-6.
The Lab-L restriction is our conservative adaptation, not a tongue-specific
efficacy claim. RGB roundtrips may still introduce quantization/gamut changes.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image


def operation_settings(preprocessing: dict[str, Any], name: str, defaults: dict[str, Any]) -> dict[str, Any]:
    legacy = (preprocessing.get('augmentations') or {}).get(name, False)
    if name in preprocessing and legacy is not False:
        raise ValueError(f'Duplicate {name} settings: use preprocessing.{name} only')
    value = preprocessing.get(name, legacy)
    if isinstance(value, bool):
        return {**defaults, 'enabled': value}
    if not isinstance(value, dict):
        raise TypeError(f'{name} must be a boolean or mapping')
    unknown = set(value) - set(defaults) - {'enabled'}
    if unknown:
        raise ValueError(f'Unknown {name} parameters: {sorted(unknown)}')
    result = {**defaults, 'enabled': False, **value}
    if not isinstance(result['enabled'], bool):
        raise TypeError(f'{name}.enabled must be a boolean')
    return result


def positive_number(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')


class ImagePreprocessor:
    """Image-only, deterministic processing shared by train, val and inference."""

    def __init__(self, preprocessing: dict[str, Any]) -> None:
        color = preprocessing.get('standardize_color', False)
        if not isinstance(color, bool):
            raise TypeError('standardize_color must be a boolean')
        if color:
            raise NotImplementedError('Color standardization requires calibrated reference data; set standardize_color=false')
        self.denoising = operation_settings(preprocessing, 'denoising', {
            'method': 'nlm_lab_l', 'h': 3.0, 'template_window_size': 7, 'search_window_size': 21,
        })
        self.clahe = operation_settings(preprocessing, 'clahe', {
            'method': 'lab_l', 'clip_limit': 2.0, 'tile_grid_size': [8, 8],
        })
        if self.denoising['method'] != 'nlm_lab_l' or self.clahe['method'] != 'lab_l':
            raise ValueError('Supported methods: denoising=nlm_lab_l, clahe=lab_l')
        positive_number(self.denoising['h'], 'denoising.h')
        for key in ('template_window_size', 'search_window_size'):
            value = self.denoising[key]
            if type(value) is not int or value <= 0 or value % 2 != 1:
                raise ValueError(f'denoising.{key} must be a positive odd integer')
        if self.denoising['search_window_size'] < self.denoising['template_window_size']:
            raise ValueError('search_window_size must be >= template_window_size')
        positive_number(self.clahe['clip_limit'], 'clahe.clip_limit')
        grid = self.clahe['tile_grid_size']
        if not isinstance(grid, (list, tuple)) or len(grid) != 2 or any(type(v) is not int or v <= 0 for v in grid):
            raise ValueError('clahe.tile_grid_size must contain two positive integers (tile counts)')

    @property
    def enabled(self) -> bool:
        return self.denoising['enabled'] or self.clahe['enabled']

    def __call__(self, image: Image.Image) -> Image.Image:
        if not self.enabled:
            return image
        import cv2
        # Explicit RGB conversion; never use cv2's BGR convention on PIL data.
        lab = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2LAB)
        if self.denoising['enabled']:
            lab[..., 0] = cv2.fastNlMeansDenoising(
                lab[..., 0], None, float(self.denoising['h']),
                self.denoising['template_window_size'], self.denoising['search_window_size'],
            )
        if self.clahe['enabled']:
            lab[..., 0] = cv2.createCLAHE(
                clipLimit=float(self.clahe['clip_limit']), tileGridSize=tuple(self.clahe['tile_grid_size']),
            ).apply(lab[..., 0])
        # One Lab roundtrip when both operations are selected.
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))

    def describe(self) -> dict[str, Any]:
        return {'denoising': dict(self.denoising), 'clahe': dict(self.clahe),
                'standardize_color': False, 'order': ['denoising', 'clahe'],
                'scope': 'all_splits_before_geometric_augmentation_and_padding'}
