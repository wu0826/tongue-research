import copy
import importlib.util
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from datasets.instance_augmentation import binary_mask_to_annotation, instaboost_settings
from datasets.transforms import build_basic_transform


class InstaBoostContractTests(unittest.TestCase):
    def test_classification_and_unspecified_tasks_reject_enabled_instaboost(self):
        for task in (None, 'classification'):
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, 'segmentation'):
                build_basic_transform({'preprocessing': {'instaboost': True}}, training=True, task=task)

    def test_eval_never_constructs_random_augmentation(self):
        transform = build_basic_transform({'preprocessing': {'instaboost': True}}, task='segmentation')
        self.assertIsNone(transform.instance_augmentation)

    def test_invalid_instance_settings_rejected(self):
        for settings in ({'probability': 0}, {'probability': float('nan')}, {'dx': 2.5},
                         {'scale': [1.1, .9]}, {'theta': [-1.5, 1]}, {'heatmap': 'false'},
                         {'min_area_ratio': 1.2}, {'color_prob': .5}, {'heatmap': True}):
            with self.subTest(settings=settings), self.assertRaises((TypeError, ValueError)):
                instaboost_settings({'instaboost': {'enabled': True, **settings}})


@unittest.skipUnless(importlib.util.find_spec('instaboostfast') and importlib.util.find_spec('pycocotools'),
                     'Install optional InstaBoost dependencies to run real-backend integration tests')
class InstaBoostIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((96, 128), dtype=np.uint8)
        self.mask[25:75, 40:90] = 1
        pixels = np.full((96, 128, 3), [30, 40, 50], dtype=np.uint8)
        pixels[self.mask > 0] = [180, 70, 90]
        self.image = Image.fromarray(pixels)
        self.config = {'preprocessing': {'image_size': [96, 128], 'resize_mode': 'letterbox',
                       'instaboost': {'enabled': True, 'probability': 1.0}}}
        self.sample = {'image': self.image, 'mask': Image.fromarray(self.mask * 255), 'meta': {'split': 'train'}}

    def test_rle_roundtrip_preserves_holes_disconnected_parts_and_corner_foreground(self):
        import pycocotools.mask as coco_mask
        masks = [self.mask, np.ones((4, 5), dtype=np.uint8)]
        hole = self.mask.copy()
        hole[35:40, 45:50] = 0
        hole[0, 0] = 1
        masks.append(hole)
        for mask in masks:
            annotation = binary_mask_to_annotation(mask)
            decoded = coco_mask.decode(coco_mask.frPyObjects(annotation['segmentation'], *mask.shape))
            np.testing.assert_array_equal(decoded, mask)

    def test_real_backend_changes_image_and_mask_reproducibly_without_numpy_state_leak(self):
        transform = build_basic_transform(self.config, training=True, task='segmentation')
        random.seed(42)
        np.random.seed(123)
        state = np.random.get_state()
        first = transform(self.sample)
        after = np.random.get_state()
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])
        random.seed(42)
        second = transform(self.sample)
        torch.testing.assert_close(first['image'], second['image'], rtol=0, atol=0)
        torch.testing.assert_close(first['mask'], second['mask'], rtol=0, atol=0)
        self.assertEqual(first['instance_augmentation']['status'], 'applied')
        self.assertFalse(np.array_equal(first['mask'][0].numpy(), self.mask))
        self.assertEqual(set(first['mask'].unique().tolist()), {0., 1.})
        self.assertEqual(transform.describe()['instaboost']['color_prob'], 0.0)
        # Synthetic red foreground should track the mask after interpolation.
        foreground = (first['image'][0] > .5) & (first['image'][1] < .5)
        target = first['mask'][0].bool()
        self.assertGreater(float((foreground & target).sum() / (foreground | target).sum()), .95)

    def test_missing_mask_and_classification_labels_fail_closed(self):
        transform = build_basic_transform(self.config, training=True, task='segmentation')
        for sample in ({'image': self.image}, {**self.sample, 'label': 2},
                       {**self.sample, 'feature_labels': [1, 0]},
                       {**self.sample, 'meta': {'split': 'val'}}):
            with self.subTest(sample=list(sample)), self.assertRaises(ValueError):
                transform(sample)

    def test_degenerate_backend_result_is_rejected_and_original_pair_retained(self):
        transform = build_basic_transform(self.config, training=True, task='segmentation')
        with patch('instaboostfast.get_new_data', return_value=([], np.zeros((96, 128, 3), dtype=np.uint8))):
            result = transform(self.sample)
        self.assertEqual(result['instance_augmentation']['status'], 'rejected_area')
        np.testing.assert_array_equal(result['mask'][0].numpy(), self.mask)

    def test_unreliable_upstream_heatmap_path_is_explicitly_rejected(self):
        config = copy.deepcopy(self.config)
        config['preprocessing']['instaboost']['heatmap'] = True
        with self.assertRaisesRegex(ValueError, 'divide by zero'):
            build_basic_transform(config, training=True, task='segmentation')


if __name__ == '__main__':
    unittest.main()
