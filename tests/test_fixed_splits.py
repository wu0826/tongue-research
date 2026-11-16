import copy
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from datasets.base_dataset import DatasetRecord
from datasets.splits import apply_fixed_splits, image_hashes, read_split_manifest
from datasets.tongue_dataset import build_segmentation_records, build_train_val_datasets


class FixedSplitTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifest = self.root / "splits.csv"
        self.rows = []
        for index, split in enumerate(("train", "val", "test")):
            path = self.root / f"{index}.png"
            Image.new("RGB", (8, 8), (index * 80, 10, 20)).save(path)
            sha, pixel = image_hashes(path)
            self.rows.append(dict(group_id=str(index), image_path=path.name,
                                  mask_path=path.name, mask_sha256=sha,
                                  split=split, sha256=sha, pixel_sha256=pixel))
        self.write_rows()

    def write_rows(self):
        with self.manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def test_reencoded_copy_inherits_assignment(self):
        copy_path = self.root / "renamed.bmp"
        with Image.open(self.root / "1.png") as image:
            image.save(copy_path)
        assigned = apply_fixed_splits(
            [DatasetRecord("renamed", copy_path, split="train")], self.manifest, self.root,
        )
        self.assertEqual(assigned[0].split, "val")

    def test_changed_image_fails_closed(self):
        Image.new("RGB", (8, 8), "white").save(self.root / "0.png")
        with self.assertRaisesRegex(ValueError, "changed"):
            read_split_manifest(self.manifest, self.root)

    def test_duplicate_pixels_across_splits_rejected(self):
        duplicate = copy.deepcopy(self.rows[0])
        duplicate.update(group_id="duplicate", image_path="copy.png", split="test")
        (self.root / "copy.png").write_bytes((self.root / "0.png").read_bytes())
        self.rows.append(duplicate)
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "leakage"):
            read_split_manifest(self.manifest, self.root)

    def test_same_group_across_splits_rejected(self):
        self.rows[1]["group_id"] = self.rows[0]["group_id"]
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "leakage"):
            read_split_manifest(self.manifest, self.root)

    def test_unregistered_image_rejected(self):
        path = self.root / "unknown.png"
        Image.new("RGB", (8, 8), "white").save(path)
        with self.assertRaisesRegex(ValueError, "absent"):
            apply_fixed_splits([DatasetRecord("unknown", path)], self.manifest, self.root)

    def test_test_set_never_enters_training_even_with_different_seed_ratio(self):
        config = {"dataset": {"split_manifest": "splits.csv"}, "segmentation": {}}
        first = build_train_val_datasets(config, self.root, .1, 42, require_masks=True)
        second = build_train_val_datasets(config, self.root, .5, 123, require_masks=True)
        self.assertEqual([[r.image_id for r in ds.records] for ds in first], [["0"], ["1"]])
        self.assertEqual([[r.image_id for r in ds.records] for ds in first],
                         [[r.image_id for r in ds.records] for ds in second])
        self.assertEqual([r.image_id for r in build_segmentation_records(config["dataset"], self.root)
                          if r.split == "test"], ["2"])

    def test_old_checkpoint_cannot_generate_evaluation_masks(self):
        from scripts.predict_masks import load_segmentation_model
        config = {"dataset": {"split_manifest": "splits.csv"}}
        trainer = SimpleNamespace(device="cpu", model=MagicMock())
        with patch("scripts.predict_masks.SegmentationTrainer", return_value=trainer), \
             patch("scripts.predict_masks.torch.load", return_value={}):
            with self.assertRaisesRegex(ValueError, "Retrain"):
                load_segmentation_model(config, project_root=self.root,
                                        checkpoint_path=self.root / "old.pt",
                                        require_matching_split=True)
        trainer.model.load_state_dict.assert_not_called()

    def test_same_split_with_old_preprocessing_cannot_be_evaluated(self):
        from datasets.splits import split_manifest_digest
        from scripts.predict_masks import load_segmentation_model
        config = {"dataset": {"split_manifest": "splits.csv"}, "preprocessing": {"resize_mode": "letterbox"}}
        trainer = SimpleNamespace(device="cpu", model=MagicMock())
        checkpoint = {"split_manifest_sha256": split_manifest_digest(config, self.root),
                      "preprocessing_sha256": "old_stretch"}
        with patch("scripts.predict_masks.SegmentationTrainer", return_value=trainer), \
             patch("scripts.predict_masks.torch.load", return_value=checkpoint):
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                load_segmentation_model(config, project_root=self.root,
                                        checkpoint_path=self.root / "old.pt", require_matching_split=True)

    def test_manifest_builder_uses_configured_clean_bmp_directory(self):
        from scripts.build_classification_manifest import parse_args, source_specs
        config_path = self.root / "config.yaml"
        config_path.write_text("dataset:\n  fixed_splits:\n    bmp_image_dir: data/clean_originals\n", encoding="utf-8")
        with patch("sys.argv", ["build_classification_manifest.py", "--config", str(config_path)]):
            args = parse_args()
        self.assertEqual(source_specs(args)[0].image_dir_candidates[0], "data/clean_originals")


if __name__ == "__main__":
    unittest.main()
