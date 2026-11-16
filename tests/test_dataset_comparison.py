import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from datasets.source_comparison import build_epoch_plan, planned_batch, load_comparison_config
from datasets.tonguexpert import file_digest
from models.mixed_tongue import MixedTongueModel
from trainers.source_comparison import SourceComparisonTrainer, phenotype_micro_loss
from scripts.run_dataset_comparison import preflight
from test_mixed_tongue import TinyBackbone


class DatasetComparisonTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_frozen_counts_have_exact_exposure_and_354_updates_without_replacement(self):
        te, native = [f't{i}' for i in range(1284)], [f'n{i}' for i in range(1416)]
        plan = build_epoch_plan(te, native, 42, 1)
        self.assertEqual(plan, build_epoch_plan(te, native, 42, 1))
        self.assertNotEqual(plan, build_epoch_plan(te, native, 42, 2))
        self.assertEqual(plan['steps'], 354)
        self.assertEqual(sorted(x for batch in plan['batches'] for x in batch['primary']), sorted(te))
        self.assertEqual(sorted(x for batch in plan['batches'] for x in batch['native']), sorted(native))
        self.assertEqual(sum(len(batch['primary']) == 4 for batch in plan['batches']), 222)
        self.assertEqual(sum(len(batch['primary']) == 3 for batch in plan['batches']), 132)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            build_epoch_plan(['a', 'a'], ['b'], 42, 1)

    def test_primary_augmentation_and_global_rng_are_independent_of_extra_source_calls(self):
        class RandomDataset:
            def __getitem__(self, index):
                return {'image': torch.tensor([random.random()]), 'targets': torch.tensor([index]),
                        'objects': {}, 'source_dataset': 'test', 'image_id': str(index)}
        dataset = RandomDataset()
        lookup = {'te': 1, 'native': 2}
        random.seed(71)
        before = random.getstate()
        first = planned_batch(dataset, lookup, ['te'], 42, 1)
        planned_batch(dataset, lookup, ['native'], 42, 1)
        second = planned_batch(dataset, lookup, ['te'], 42, 1)
        torch.testing.assert_close(first['image'], second['image'])
        self.assertEqual(before, random.getstate())

    def test_sparse_weighted_microbatch_gradients_equal_full_batch_with_deterministic_model(self):
        targets = torch.tensor([[0, -100], [1, 0], [-100, 1], [1, 1]])
        weights = {'a': torch.tensor([2., .5]), 'b': torch.tensor([.7, 1.3])}
        left = {name: torch.randn(4, 2, requires_grad=True) for name in weights}
        right = {name: value.detach().clone().requires_grad_() for name, value in left.items()}
        full = phenotype_micro_loss(left, targets, targets, ['a', 'b'], weights)
        full.backward()
        split = sum(phenotype_micro_loss({key: value[start:start+1] for key, value in right.items()},
                                        targets[start:start+1], targets, ['a', 'b'], weights) for start in range(4))
        split.backward()
        torch.testing.assert_close(full, split)
        for task in weights:
            torch.testing.assert_close(left[task].grad, right[task].grad)

    def test_registered_profiles_only_enable_the_requested_seed42_100_epoch_comparison(self):
        root = Path(__file__).resolve().parents[1]
        for group, name in [('A', 'comparison_te_only_v1.yaml'), ('B', 'comparison_te_shezhen_v1.yaml')]:
            config, _, _, plan = load_comparison_config(root / 'configs' / name, root)
            self.assertEqual(config['comparison']['group'], group)
            self.assertEqual(config['training']['epochs'], 100)
            self.assertEqual(config['comparison']['checkpoints'], [20, 100])
            self.assertEqual(plan['seeds'], [42])

    def test_memory_preflight_releases_failed_attempt_and_selects_smaller_microbatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = {'training': {'physical_microbatch_size': 4, 'min_microbatch_size': 1}}
            with patch('scripts.run_dataset_comparison.preflight_attempt', side_effect=[torch.cuda.OutOfMemoryError(), 'bf16']) as attempt:
                self.assertEqual(preflight(config, {}, {}, 'test', Path(temporary)), 2)
                self.assertEqual([call.args[4] for call in attempt.call_args_list], [4, 2])

    def test_synthetic_pair_fit_snapshots_resume_initialization_and_inactive_native_head(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'weights.bin').write_bytes(b'synthetic')
            rows = []
            for split, te_n, native_n in [('train', 9, 12), ('val', 2, 2)]:
                for source, count in [('TonguExpertDatabase', te_n), ('shezhen_datasets1', native_n)]:
                    for index in range(count):
                        name = f'{split}_{source}_{index}'
                        Image.new('RGB', (16, 16), (40 + index * 5, 50, 90)).save(root / (name + '.png'))
                        row = {'sample_id': name, 'image_path': name + '.png', 'source_dataset': source,
                               'split': split, 'color': str(index % 2) if source == 'TonguExpertDatabase' else '-100'}
                        if source == 'shezhen_datasets1':
                            (root / (name + '.txt')).write_text('1 .5 .5 .6 .6\n')
                            row['yolo_annotation_path'] = name + '.txt'
                        rows.append(row)
            folder = root / 'plans/seed42'
            folder.mkdir(parents=True)
            files = {}
            for epoch in (1, 2):
                plan = build_epoch_plan([row['sample_id'] for row in rows if row['split'] == 'train' and row['source_dataset'] == 'TonguExpertDatabase'],
                                        [row['sample_id'] for row in rows if row['split'] == 'train' and row['source_dataset'] == 'shezhen_datasets1'], 42, epoch)
                path = folder / f'epoch{epoch:03d}.json'
                path.write_text(json.dumps(plan))
                files[path.relative_to(folder.parent).as_posix()] = file_digest(path)
            (folder.parent / 'metadata.json').write_text(json.dumps({'protocol': 'fixture', 'files': files}))
            settings = {'class_loss_weight': 1., 'box_l1_weight': 5., 'box_giou_weight': 2.,
                        'phenotype_weight': 1., 'native_weight': 1., 'num_queries': 4}
            config = {'seed': 42, 'training_enabled': True, 'training_ready': True,
                      'experiment_kind': 'fixture', 'preprocessing': {'image_size': [16, 16]}, 'adapter': settings,
                      'training': {'epochs': 2, 'batch_size': 2, 'physical_microbatch_size': 2, 'precision': 'off',
                                   'backbone_lr': .001, 'head_lr': .01, 'weight_decay': 0., 'cosine_min_ratio': .1,
                                   'warmup_epochs': 0, 'num_workers': 0, 'grad_clip_norm': 1., 'resume_interval': 1},
                      'comparison': {'group': 'A', 'data_dir': 'plans', 'checkpoints': [1, 2], 'expected_updates_per_epoch': 3}}
            baseline = {'tasks': {'color': {'classes': ['a', 'b']}}, 'models': {'test': 'weights.bin'}, 'feature_dim': 8}
            policy = {'source_dictionary_review_complete': True, 'unmatched_prediction_supervision': 'ignore',
                      'native_classes': {0: 'a', 1: 'b', 2: 'c'}, 'ignored_native_ids': []}
            build = lambda *args: MixedTongueModel(TinyBackbone(), {'color': 2}, 3, 4, 8, dropout=0.)
            with patch('trainers.mixed_tongue.load_mixed_registry', return_value=(rows, {'manifest_sha256': 'fixture'})), \
                    patch('trainers.mixed_tongue.build_mixed_model', side_effect=build):
                a = SourceComparisonTrainer(config, baseline, policy, root, 'test', root / 'A', root / 'initial', device='cpu')
                initial_native = a.model.native_classes.weight.detach().clone()
                a_report = a.fit()
                torch.testing.assert_close(a.model.native_classes.weight, initial_native)
                a.load_resume(root / 'A/resume.pt')
                self.assertEqual(a.start_epoch, 3)
                config_b = copy.deepcopy(config)
                config_b['comparison']['group'] = 'B'
                b = SourceComparisonTrainer(config_b, baseline, policy, root, 'test', root / 'B', root / 'initial', device='cpu')
                b_report = b.fit()
                self.assertEqual(a_report['common_initial_model_sha256'], b_report['common_initial_model_sha256'])
                for left, right in zip(a_report['history'], b_report['history']):
                    self.assertEqual(left['train']['optimizer_steps'], 3)
                    self.assertEqual(left['train']['primary_images'], 9)
                    self.assertEqual(left['train']['primary_exposure_sha256'], right['train']['primary_exposure_sha256'])
                    self.assertEqual(right['train']['native_auxiliary']['images'], 12)
                self.assertEqual(a_report['snapshots']['epoch001']['selected_epoch'], 1)
                self.assertEqual(b_report['snapshots']['epoch002']['selected_epoch'], 2)
                self.assertEqual(a_report['evaluation']['native_auxiliary']['images'], 0)
                self.assertEqual(b_report['evaluation']['native_auxiliary']['images'], 2)


if __name__ == '__main__':
    unittest.main()
