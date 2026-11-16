"""Adapter for the author's instaboostfast 0.1.2 (ICCV 2019).

Uses same-image random InstaBoost, not arbitrary cross-image copy/paste.
One foreground tongue mask is encoded losslessly as uncompressed COCO RLE.
This semantic-segmentation adaptation does not establish anatomical validity.
"""
from __future__ import annotations

import random
from importlib.metadata import version
from typing import Any

import numpy as np
from PIL import Image

from .image_preprocessing import operation_settings, positive_number


def instaboost_settings(preprocessing: dict[str, Any]) -> dict[str, Any]:
    settings = operation_settings(preprocessing, 'instaboost', {
        'backend': 'instaboostfast', 'probability': 0.5, 'scale': [0.95, 1.05],
        'dx': 30, 'dy': 30, 'theta': [-3, 3], 'heatmap': False,
        'min_area_ratio': 0.85, 'max_area_ratio': 1.2,
    })
    if settings['backend'] != 'instaboostfast':
        raise ValueError('Only the author-provided instaboostfast backend is supported')
    probability = settings['probability']
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not np.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError('instaboost.probability must be in (0, 1]; use enabled=false to disable')
    scale, theta = settings['scale'], settings['theta']
    if not isinstance(scale, (list, tuple)) or len(scale) != 2:
        raise ValueError('instaboost.scale requires [min, max]')
    for value in scale:
        positive_number(value, 'instaboost.scale')
    if scale[0] > scale[1]:
        raise ValueError('instaboost.scale must be ordered')
    if not isinstance(theta, (list, tuple)) or len(theta) != 2 or any(type(v) is not int for v in theta) or theta[0] > theta[1]:
        raise ValueError('instaboost.theta requires ordered integer degrees')
    for key in ('dx', 'dy'):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f'instaboost.{key} must be a positive integer divisor')
    if not isinstance(settings['heatmap'], bool):
        raise TypeError('instaboost.heatmap must be a boolean')
    if settings['heatmap']:
        raise ValueError('instaboostfast 0.1.2 heatmap normalization can divide by zero; use verified random InstaBoost with heatmap=false')
    for key in ('min_area_ratio', 'max_area_ratio'):
        positive_number(settings[key], f'instaboost.{key}')
    if not 0 < settings['min_area_ratio'] <= 1 <= settings['max_area_ratio']:
        raise ValueError('InstaBoost area ratios must bracket 1')
    return settings


def binary_mask_to_annotation(mask: np.ndarray) -> dict[str, Any]:
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all() or not mask.any():
        raise ValueError('InstaBoost requires a nonempty binary 2D mask')
    flat = mask.astype(np.uint8).ravel(order='F')
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.r_[0, boundaries, flat.size]).astype(int).tolist()
    if flat[0]:
        counts.insert(0, 0)
    ys, xs = np.nonzero(mask)
    return {'category_id': 1, 'iscrowd': 0, 'area': int(mask.sum()),
            'bbox': [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
            'segmentation': {'size': list(mask.shape), 'counts': counts}}


class InstaBoostAugmentation:
    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = dict(settings)
        try:
            import instaboostfast
            import pycocotools.mask
        except ImportError as error:
            raise ImportError('InstaBoost requires requirements-instaboost.txt; see PREPROCESSING_RESEARCH.md') from error
        if version('instaboostfast') != '0.1.2':
            raise RuntimeError('This adapter is verified against instaboostfast==0.1.2')

    def describe(self) -> dict[str, Any]:
        return {**self.settings, 'version': '0.1.2', 'color_prob': 0.0,
                'scope': 'segmentation_train_only', 'annotation_mode': 'single_tongue_uncompressed_rle'}

    def __call__(self, image: Image.Image, mask: Image.Image | None, sample: dict[str, Any]):
        if mask is None:
            raise ValueError('InstaBoost requires a ground truth mask')
        if sample.get('label') is not None or sample.get('feature_labels') is not None:
            raise ValueError('InstaBoost cannot reuse constitution/feature labels on synthetic images')
        if sample.get('meta', {}).get('split') in ('val', 'test'):
            raise ValueError('InstaBoost must never augment validation or test samples')
        if random.random() >= self.settings['probability']:
            return image, mask, {'status': 'not_selected'}
        import cv2
        import instaboostfast
        import pycocotools.mask as coco_mask
        binary = (np.asarray(mask) >= 128).astype(np.uint8)
        annotations = [binary_mask_to_annotation(binary)]
        config = instaboostfast.InstaBoostConfig(
            action_candidate=('normal',), action_prob=(1,),
            scale=tuple(self.settings['scale']), dx=self.settings['dx'], dy=self.settings['dy'],
            theta=tuple(self.settings['theta']), color_prob=0.0, heatmap_flag=self.settings['heatmap'],
        )
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        # Upstream uses both Python and NumPy RNG. Derive its NumPy seed from
        # the worker-seeded Python RNG; do not perturb caller NumPy state.
        numpy_state = np.random.get_state()
        try:
            np.random.seed(random.getrandbits(32))
            new_annotations, new_bgr = instaboostfast.get_new_data(annotations, bgr.copy(), config)
        finally:
            np.random.set_state(numpy_state)
        if new_bgr.shape != bgr.shape or new_bgr.dtype != np.uint8:
            raise ValueError('InstaBoost returned an invalid image')
        result = np.zeros(binary.shape, dtype=np.uint8)
        for annotation in new_annotations:
            segmentation = annotation['segmentation']
            rle = coco_mask.frPyObjects(segmentation, *binary.shape)
            if isinstance(rle, list):
                rle = coco_mask.merge(rle)
            decoded = coco_mask.decode(rle)
            if decoded.shape != binary.shape:
                raise ValueError('InstaBoost returned an invalid mask size')
            result |= (decoded > 0).astype(np.uint8)
        ratio = float(result.sum()) / float(binary.sum())
        if not self.settings['min_area_ratio'] <= ratio <= self.settings['max_area_ratio']:
            return image, mask, {'status': 'rejected_area', 'area_ratio': ratio}
        changed = not np.array_equal(result, binary) or not np.array_equal(new_bgr, bgr)
        return (Image.fromarray(cv2.cvtColor(new_bgr, cv2.COLOR_BGR2RGB)),
                Image.fromarray(result * 255),
                {'status': 'applied' if changed else 'unchanged', 'area_ratio': ratio})
