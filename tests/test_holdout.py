"""Group, duplicate and exact-count contracts for a future independent test split."""
from collections import Counter
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from datasets.holdout import UnionFind, grouped_three_way_split, near_pairs
from datasets.tonguexpert import prepare_feature_registry

ROOT = Path(__file__).resolve().parents[1]


class HoldoutTests(unittest.TestCase):
    def test_near_duplicate_requires_two_hashes_and_supports_cross_dataset_search(self):
        hashes = [(0, 0), (1, 1), (1, 255)]
        self.assertEqual(list(near_pairs(hashes, threshold=1)), [(0, 1, 1, 1)])
        self.assertEqual(list(near_pairs([(0, 0)], [(1, 1), (0, 255)], 1)), [(0, 0, 1, 1)])

    def test_transitive_groups_stay_together(self):
        groups = UnionFind(5)
        groups.union(0, 2)
        groups.union(2, 4)
        self.assertEqual(groups.find(0), groups.find(4))
        self.assertNotEqual(groups.find(0), groups.find(1))

    def test_three_way_split_is_exact_stratified_reproducible_and_group_disjoint(self):
        labels = np.zeros((120, 4), dtype=int)
        for index in range(60):
            labels[index, index % 2] = 1
            labels[index, 2 + (index // 2) % 2] = 1
        known = [index < 60 for index in range(120)]
        group_ids = [str(index) for index in range(120)]
        group_ids[1], group_ids[65] = group_ids[0], group_ids[64]
        args = (group_ids, labels, known, 12, 11, 6, 5, 42)
        first = grouped_three_way_split(*args)
        self.assertEqual(first, grouped_three_way_split(*args))
        self.assertEqual(dict(Counter(first)), {'train': 97, 'val': 11, 'test': 12})
        self.assertEqual(Counter(split for split, observed in zip(first, known) if observed),
                         Counter(train=49, val=5, test=6))
        self.assertEqual(first[0], first[1])
        self.assertEqual(first[64], first[65])
        for split in ('train', 'val', 'test'):
            self.assertTrue((labels[np.array(first) == split].sum(0) > 0).all())
        for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
            self.assertFalse({group for group, split in zip(group_ids, first) if split == left} &
                             {group for group, split in zip(group_ids, first) if split == right})

    def test_holdout_cannot_silently_be_prepared_as_a_two_way_split(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {'source': {'manifest_dir': 'holdout', 'test_ratio': .1}}
            with self.assertRaisesRegex(ValueError, 'must not become a two-way split'):
                prepare_feature_registry(config, Path(directory))

    def test_exact_counts_never_break_a_protected_pair(self):
        identifiers = [str(index // 2) for index in range(120)]
        labels = np.array([[int(index % 2 == 0), int(index % 2 == 1)] for index in range(120)])
        with self.assertRaisesRegex(ValueError, 'singleton groups'):
            grouped_three_way_split(identifiers, labels, [True] * 120, 13, 11, 13, 11, 42)

    def test_holdout_training_is_disabled_before_creating_a_trainer(self):
        import sys
        from scripts.train_transfer_stage import main
        with tempfile.TemporaryDirectory() as directory, patch.object(sys, 'argv',
                ['train_transfer_stage.py', '--config', str(ROOT / 'configs/tongue_features_holdout.yaml'),
                 '--model', 'resnet50', '--stage', 'phenotype', '--output-dir', directory]), \
                patch('scripts.train_transfer_stage.TransferTrainer') as trainer:
            with self.assertRaisesRegex(ValueError, 'Training is disabled'):
                main()
            trainer.assert_not_called()

    def test_parent_runner_cannot_start_training_or_create_an_output(self):
        from scripts.run_tongue_feature_comparison import run
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'not_created'
            with patch('scripts.run_tongue_feature_comparison.subprocess.run') as child:
                with self.assertRaisesRegex(ValueError, 'Training is disabled'):
                    run(ROOT / 'configs/tongue_features_holdout.yaml', output_dir=target)
                child.assert_not_called()
            self.assertFalse(target.exists())

    def test_old_split_checkpoint_is_rejected_before_loading_any_weights(self):
        import json
        from models.tongue_features import load_feature_model
        new = yaml.safe_load((ROOT / 'configs/tongue_features_holdout.yaml').read_text(encoding='utf-8'))
        old = yaml.safe_load((ROOT / 'configs/tongue_features_legacy_v2.yaml').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / 'resnet50/phenotype'
            stage.mkdir(parents=True)
            (root / 'config_snapshot.json').write_text(json.dumps(old))
            with patch('models.tongue_features.torch.load') as weight_loader:
                with self.assertRaisesRegex(ValueError, 'protocol differs'):
                    load_feature_model(new, 'resnet50', stage / 'best.pt')
                weight_loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
