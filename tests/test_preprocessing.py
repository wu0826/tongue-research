import random
import unittest

import numpy as np
import torch
from PIL import Image

from datasets.transforms import BasicImageMaskTransform, build_basic_transform
from evaluators.segmentation_metrics import summarize_segmentation_metrics


class PreprocessingTests(unittest.TestCase):
    def test_seed_applies_before_model_initialization(self):
        from trainers.base_trainer import BaseTrainer
        config = {"project": {"seed": 17}, "runtime": {"torch_num_threads": 1}}
        BaseTrainer(config)
        first = torch.nn.Linear(8, 4).weight.detach().clone()
        BaseTrainer(config)
        second = torch.nn.Linear(8, 4).weight.detach().clone()
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_cpu_thread_setting_precedes_weight_initialization(self):
        from trainers.base_trainer import BaseTrainer
        original_threads = torch.get_num_threads()
        try:
            BaseTrainer({"runtime": {"torch_num_threads": 1}})
            self.assertEqual(torch.get_num_threads(), 1)
            sample = torch.linspace(-.99, .99, 10000)
            reference = sample.erfinv()
            sample.erfinv_()
            self.assertTrue(torch.isfinite(sample).all())
            torch.testing.assert_close(sample, reference)
        finally:
            torch.set_num_threads(original_threads)

    def test_positive_logits_are_explicitly_converted(self):
        target = torch.ones(1, 1, 8, 8)
        result = summarize_segmentation_metrics(torch.full_like(target, .2), target, from_logits=True)
        self.assertEqual(result["dice"], 1.)
        self.assertEqual(result["miou"], 1.)

    def test_probability_is_not_sigmoided_twice(self):
        target = torch.ones(1, 1, 8, 8)
        result = summarize_segmentation_metrics(torch.full_like(target, .2), target)
        self.assertLess(result["dice"], 1e-5)

    def test_probability_contract_rejects_logits(self):
        with self.assertRaises(ValueError):
            summarize_segmentation_metrics(torch.full((1, 1, 8, 8), 2.), torch.zeros(1, 1, 8, 8))

    def test_background_accuracy_cannot_hide_failed_foreground(self):
        target = torch.tensor([[[[1., 0.], [0., 0.]]]])
        result = summarize_segmentation_metrics(torch.zeros_like(target), target)
        self.assertEqual(result["pixel_accuracy"], .75)
        self.assertLess(result["dice"], 1e-5)
        self.assertAlmostEqual(result["miou"], .375, places=5)

    def test_empty_masks_and_full_masks_are_finite(self):
        for value in (0., 1.):
            mask = torch.full((1, 1, 8, 8), value)
            result = summarize_segmentation_metrics(mask, mask)
            self.assertEqual(result["dice"], 1.)
            self.assertEqual(result["miou"], 1.)

    def test_letterbox_preserves_geometry_and_restores_mask(self):
        from datasets.transforms import restore_mask_to_original
        source = Image.new("L", (160, 80), 0)
        source.paste(255, (40, 20, 120, 60))
        transform = BasicImageMaskTransform(image_size=(160, 160), resize_mode="letterbox")
        output = transform({"image": source.convert("RGB"), "mask": source})
        # The 80x40 rectangle must remain 80x40 rather than become 80x80.
        coords = torch.nonzero(output["mask"][0])
        self.assertEqual((int(coords[:, 0].max()-coords[:, 0].min()+1),
                          int(coords[:, 1].max()-coords[:, 1].min()+1)), (40, 80))
        restored = restore_mask_to_original(output["mask"], output["spatial"])
        self.assertEqual(tuple(restored.shape), (1, 80, 160))
        np.testing.assert_array_equal(restored[0].numpy(), np.asarray(source) > 0)

    def test_grayscale_noise_does_not_become_foreground(self):
        mask = Image.fromarray(np.array([[0, 1, 127, 128, 254, 255]], dtype=np.uint8))
        output = BasicImageMaskTransform(image_size=(1, 6))({"image": mask.convert("RGB"), "mask": mask})
        self.assertEqual(output["mask"].flatten().tolist(), [0., 0., 0., 1., 1., 1.])

    def test_portrait_letterbox_with_odd_padding_roundtrip(self):
        from datasets.transforms import restore_mask_to_original
        mask = Image.new("L", (81, 160), 255)
        output = BasicImageMaskTransform(image_size=(160, 160), resize_mode="letterbox")(
            {"image": mask.convert("RGB"), "mask": mask})
        self.assertEqual(output["spatial"]["padding"], [39, 0, 40, 0])
        restored = restore_mask_to_original(output["mask"], output["spatial"])
        self.assertTrue(torch.all(restored == 1))
        self.assertEqual(tuple(restored.shape), (1, 160, 81))

    def test_legacy_stretch_remains_available(self):
        output = BasicImageMaskTransform(image_size=(40, 40), resize_mode="stretch")(
            {"image": Image.new("RGB", (80, 40), (255, 0, 0))})
        self.assertEqual(output["image"].shape, (3, 40, 40))
        self.assertTrue(torch.all(output["image"][0] == 1))

    def test_rgb_and_imagenet_normalization(self):
        config = {"classification": {"backbone_name": "vit_b_16", "pretrained": True},
                  "preprocessing": {"image_size": [224, 224], "normalize": True,
                                    "mean": [.485, .456, .406], "std": [.229, .224, .225]}}
        output = build_basic_transform(config)({"image": Image.new("RGB", (224, 224), (255, 0, 0))})
        torch.testing.assert_close(output["image"][:, 0, 0],
                                   torch.tensor([(1-.485)/.229, -.456/.224, -.406/.225]))

    def test_zero_one_mask_remains_valid(self):
        mask = Image.fromarray(np.array([[0, 1]], dtype=np.uint8))
        output = BasicImageMaskTransform(image_size=(1, 2))({"image": mask.convert("RGB"), "mask": mask})
        self.assertEqual(output["mask"].flatten().tolist(), [0., 1.])

    def test_only_reviewed_mask_ids_are_inverted(self):
        mask = Image.fromarray(np.array([[0, 255]], dtype=np.uint8))
        transform = BasicImageMaskTransform(image_size=(1, 2), invert_mask_ids=("reviewed",))
        for image_id, expected in (("reviewed", [1., 0.]), ("other", [0., 1.])):
            result = transform({"image": mask.convert("RGB"), "mask": mask, "image_id": image_id})
            self.assertEqual(result["mask"].flatten().tolist(), expected)

    def test_rotation_keeps_full_frame_and_image_mask_alignment(self):
        mask = Image.new("L", (160, 100), 255)
        transform = BasicImageMaskTransform(image_size=(224, 224), resize_mode="letterbox",
                                           augment=True, horizontal_flip_probability=1., rotation_degrees=15)
        random.seed(42)
        output = transform({"image": mask.convert("RGB"), "mask": mask})
        self.assertEqual(output["spatial"]["original_size"], [100, 160])
        # Expanded rotation retains canvas corners, followed by one shared letterbox.
        self.assertGreater(output["spatial"]["source_size"][0], 100)
        expected = output["image"][0] >= .5
        actual = output["mask"][0] > .5
        iou = (expected & actual).sum() / (expected | actual).sum()
        self.assertGreater(float(iou), .98)
        self.assertEqual(output["mask"].unique().tolist(), [0., 1.])

    def test_unimplemented_color_standardization_is_not_silent(self):
        with self.assertRaises(NotImplementedError):
            build_basic_transform({"preprocessing": {"standardize_color": True}})

    def test_pretrained_vit_rejects_missing_normalization(self):
        with self.assertRaises(ValueError):
            build_basic_transform({"classification": {"backbone_name": "vit_b_16", "pretrained": True},
                                   "preprocessing": {"normalize": False}})


if __name__ == "__main__":
    unittest.main()
