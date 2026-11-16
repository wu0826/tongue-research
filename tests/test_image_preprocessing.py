import copy
import hashlib
import json
import unittest

import cv2
import numpy as np
import torch
from PIL import Image

from datasets.image_preprocessing import ImagePreprocessor
from datasets.transforms import build_basic_transform, preprocessing_digest


class ImagePreprocessingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.array = rng.integers(40, 190, (64, 96, 3), dtype=np.uint8)
        self.image = Image.fromarray(self.array)

    def test_disabled_is_bit_exact_and_does_not_mutate_source(self):
        output = ImagePreprocessor({})(self.image)
        np.testing.assert_array_equal(np.asarray(output), self.array)
        np.testing.assert_array_equal(np.asarray(self.image), self.array)

    def test_legacy_true_really_enables_denoising(self):
        processor = ImagePreprocessor({'augmentations': {'denoising': True}})
        self.assertFalse(np.array_equal(np.asarray(processor(self.image)), self.array))

    def test_nlm_reduces_known_synthetic_luminance_noise(self):
        rng = np.random.default_rng(7)
        clean = np.full((96, 96), 128, dtype=np.uint8)
        noisy = np.clip(clean.astype(float) + rng.normal(0, 8, clean.shape), 0, 255).astype(np.uint8)
        image = Image.fromarray(np.repeat(noisy[..., None], 3, axis=2))
        result = np.asarray(ImagePreprocessor({'denoising': {'enabled': True, 'h': 8.0}})(image))
        self.assertLess(np.mean((result.astype(float) - 128) ** 2), np.mean((noisy.astype(float) - 128) ** 2))

    def test_clahe_increases_synthetic_low_contrast_spread(self):
        ramp = np.tile(np.linspace(110, 130, 96, dtype=np.uint8), (64, 1))
        image = Image.fromarray(np.repeat(ramp[..., None], 3, axis=2))
        result = np.asarray(ImagePreprocessor({'clahe': True})(image))
        self.assertGreater(float(result.std()), float(np.asarray(image).std()))

    def test_both_operators_match_documented_opencv_l_channel_order(self):
        settings = {'denoising': True, 'clahe': True}
        lab = cv2.cvtColor(self.array, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.fastNlMeansDenoising(lab[..., 0], None, 3.0, 7, 21)
        lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        reference = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        np.testing.assert_array_equal(np.asarray(ImagePreprocessor(settings)(self.image)), reference)

    def test_invalid_settings_are_not_silently_ignored(self):
        for settings in ({'denoising': 'true'}, {'clahe': {'enabled': 'false'}},
                         {'clahe': {'enabled': True, 'clip_limt': 2}},
                         {'denoising': {'enabled': True, 'h': float('nan')}},
                         {'denoising': {'enabled': True, 'template_window_size': 4}},
                         {'denoising': {'enabled': True, 'search_window_size': 3}},
                         {'clahe': {'enabled': True, 'clip_limit': 0}},
                         {'clahe': {'enabled': True, 'tile_grid_size': [8, 0]}},
                         {'clahe': {'enabled': True, 'method': 'rgb_equalize'}},
                         {'clahe': True, 'augmentations': {'clahe': True}}):
            with self.subTest(settings=settings), self.assertRaises((ValueError, TypeError)):
                ImagePreprocessor(settings)

    def test_photometric_operations_never_change_mask_or_labels(self):
        config = {'preprocessing': {'image_size': [64, 96], 'resize_mode': 'letterbox',
                                   'denoising': True, 'clahe': True}}
        mask = Image.new('L', self.image.size)
        mask.paste(255, (10, 10, 60, 50))
        sample = {'image': self.image, 'mask': mask, 'label': 3, 'feature_labels': [1, 0]}
        result = build_basic_transform(config)(sample)
        np.testing.assert_array_equal(result['mask'][0].numpy(), np.asarray(mask) > 0)
        self.assertEqual(result['label'], 3)
        self.assertEqual(result['feature_labels'], [1, 0])

    def test_eval_is_repeatable_and_training_uses_same_photometric_pipeline(self):
        config = {'preprocessing': {'denoising': True, 'clahe': True, 'image_size': [64, 96]}}
        val = build_basic_transform(config)
        train = build_basic_transform(config, training=True)
        torch.testing.assert_close(val({'image': self.image})['image'], val({'image': self.image})['image'], rtol=0, atol=0)
        torch.testing.assert_close(val({'image': self.image})['image'], train({'image': self.image})['image'], rtol=0, atol=0)

    def test_processed_before_padding_so_black_padding_stays_black(self):
        config = {'preprocessing': {'clahe': True, 'image_size': [128, 128], 'resize_mode': 'letterbox'}}
        result = build_basic_transform(config)({'image': self.image})
        self.assertTrue(torch.all(result['image'][:, :20, :] == 0))

    def test_baseline_digest_is_compatible_and_active_parameters_change_digest(self):
        config = {'preprocessing': {'image_size': [224, 224], 'augmentations': {'denoising': False, 'clahe': False, 'instaboost': False}}}
        previous = hashlib.sha256(json.dumps({'version': 2, 'preprocessing': config['preprocessing']}, sort_keys=True).encode()).hexdigest()
        self.assertEqual(preprocessing_digest(config), previous)
        altered = copy.deepcopy(config)
        altered['preprocessing']['denoising'] = {'enabled': True, 'h': 3}
        first = preprocessing_digest(altered)
        self.assertNotEqual(first, previous)
        altered['preprocessing']['denoising']['h'] = 4
        self.assertNotEqual(first, preprocessing_digest(altered))

    def test_description_records_effective_parameters(self):
        transform = build_basic_transform({'preprocessing': {'clahe': True}})
        self.assertEqual(transform.describe()['image_preprocessing']['clahe']['method'], 'lab_l')
        self.assertTrue(transform.describe()['image_preprocessing']['clahe']['enabled'])


if __name__ == '__main__':
    unittest.main()
