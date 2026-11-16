import copy
import csv
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from datasets.splits import image_hashes
from datasets.base_dataset import DatasetRecord
from trainers.classification_trainer import ClassificationTrainer, _compute_balanced_class_weights


class ClassificationWeightTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.rows = []
        self.registry = []
        # Balanced validation counts must not make the imbalanced train look balanced.
        for index, (split, label) in enumerate((('train', 0), ('train', 0), ('train', 0),
                                               ('train', 1), ('val', 0), ('val', 1), ('test', 1))):
            path = self.root / f'{index}.png'
            Image.new('RGB', (16, 16), (index * 30, 20, 40)).save(path)
            sha, pixel = image_hashes(path)
            self.registry.append(dict(group_id=str(index), image_path=path.name, mask_path='',
                                      mask_sha256='', split=split, sha256=sha, pixel_sha256=pixel))
            self.rows.append(dict(sample_id=str(index), source_type='fixture', source_sheet='fixture',
                                  original_image_id=str(index), image_path=path.name, label_raw=str(label),
                                  label_id=label, split=split))
        self.write_csv('split_manifest.csv', self.registry)
        self.write_csv('classification_manifest.csv', self.rows)
        self.config = {
            'project': {'seed': 42},
            'dataset': {'split_manifest': 'split_manifest.csv', 'load_masks': False},
            'classification': {'labels_manifest': 'classification_manifest.csv', 'backbone_name': 'simple_cnn',
                               'num_constitution_classes': 2, 'num_feature_labels': 1,
                               'feature_dim': 8, 'hidden_dim': 4, 'use_class_weights': True,
                               'output_dir': str(self.root / 'run')},
            'preprocessing': {'image_size': [32, 32], 'resize_mode': 'letterbox'},
            'runtime': {'torch_num_threads': 1, 'batch_size': 2, 'num_workers': 0, 'device': 'cpu',
                        'epochs': 1, 'max_train_batches': 1, 'max_val_batches': 1},
        }

    def write_csv(self, filename, rows):
        with (self.root / filename).open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def trainer(self, config=None):
        return ClassificationTrainer(config or self.config, project_root=self.root)

    def test_weights_are_computed_only_from_actual_training_samples(self):
        trainer = self.trainer()
        torch.testing.assert_close(trainer.class_weights.cpu(), torch.tensor([4 / 6, 2.]))
        self.assertEqual(trainer.class_weight_info['class_counts'], [3, 1])
        self.assertEqual(trainer.class_weight_info['num_samples'], 4)
        self.assertEqual(trainer.class_weight_info['split'], 'train')

    def test_changing_validation_and_test_labels_does_not_change_weights_or_label_digest(self):
        before = self.trainer()
        for row in self.rows:
            if row['split'] != 'train':
                row['label_id'] = 1 - row['label_id']
        self.write_csv('classification_manifest.csv', self.rows)
        after = self.trainer()
        torch.testing.assert_close(before.class_weights, after.class_weights, rtol=0, atol=0)
        self.assertEqual(before.class_weight_info['train_label_sha256'], after.class_weight_info['train_label_sha256'])

    def test_frozen_registry_overrides_stale_classification_csv_splits(self):
        for row in self.rows:
            row['split'] = 'val' if row['split'] == 'train' else 'train'
        self.write_csv('classification_manifest.csv', self.rows)
        trainer = self.trainer()
        self.assertEqual(trainer.class_weight_info['class_counts'], [3, 1])
        train, val = trainer._build_dataloaders()
        self.assertEqual(len(train.dataset), 4)
        self.assertEqual(len(val.dataset), 2)

    def test_training_label_change_changes_weights_and_provenance(self):
        before = self.trainer()
        self.rows[0]['label_id'] = 1
        self.write_csv('classification_manifest.csv', self.rows)
        after = self.trainer()
        self.assertEqual(after.class_weight_info['class_counts'], [2, 2])
        torch.testing.assert_close(after.class_weights.cpu(), torch.ones(2))
        self.assertNotEqual(before.class_weight_info['train_label_sha256'], after.class_weight_info['train_label_sha256'])

    def test_unweighted_path_remains_available(self):
        config = copy.deepcopy(self.config)
        config['classification']['use_class_weights'] = False
        trainer = self.trainer(config)
        self.assertIsNone(trainer.class_weights)
        self.assertFalse(trainer.class_weight_info['enabled'])

    def test_ignored_training_labels_are_excluded_from_counts(self):
        self.rows[0]['label_id'] = ''
        self.write_csv('classification_manifest.csv', self.rows)
        trainer = self.trainer()
        train, _ = trainer._build_dataloaders()
        self.assertEqual(trainer.class_weight_info['num_samples'], len(train.dataset))
        self.assertEqual(trainer.class_weight_info['class_counts'], [2, 1])

    def test_weight_helper_rejects_nontraining_records_and_invalid_labels(self):
        for record in (DatasetRecord('val', None, label=0, split='val'),
                       DatasetRecord('bad', None, label=2, split='train')):
            with self.subTest(record=record), self.assertRaises(ValueError):
                _compute_balanced_class_weights([record], 2)

    def test_weight_helper_rejects_empty_training_labels(self):
        with self.assertRaisesRegex(ValueError, 'labeled training'):
            _compute_balanced_class_weights([DatasetRecord('ignored', None, label=None, split='train')], 2)

    def test_fit_checkpoint_and_progress_record_train_only_weights(self):
        trainer = self.trainer()
        result = trainer.fit()
        checkpoint = torch.load(result['best_checkpoint_path'], map_location='cpu', weights_only=True)
        self.assertEqual(checkpoint['class_weight_info']['class_counts'], [3, 1])
        self.assertEqual(result['class_weight_info']['num_samples'], 4)
        import json
        progress = json.loads((self.root / 'run/metrics/classification_progress.json').read_text())
        self.assertEqual(progress['status'], 'completed')
        self.assertEqual(progress['epochs'], 1)

    def test_checkpoint_evaluator_reloads_model_and_exports_all_validation_samples(self):
        from scripts.eval_classification import evaluate_checkpoint
        result = self.trainer().fit()
        report = evaluate_checkpoint(self.config, self.root, result['best_checkpoint_path'], self.root / 'evaluation')
        self.assertEqual(report['num_samples'], 2)
        self.assertTrue(report['independent_metrics_agree'])
        self.assertTrue(report['agrees_with_checkpoint_metrics'])
        with (self.root / 'evaluation/val_predictions.csv').open(encoding='utf-8-sig') as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 2)

    def test_checkpoint_evaluator_rejects_legacy_weight_provenance(self):
        from scripts.eval_classification import evaluate_checkpoint
        result = self.trainer().fit()
        checkpoint = torch.load(result['best_checkpoint_path'], map_location='cpu', weights_only=True)
        checkpoint['class_weight_info']['contract_version'] = 1
        path = self.root / 'legacy.pt'
        torch.save(checkpoint, path)
        with self.assertRaisesRegex(ValueError, 'train-only class weights mismatch'):
            evaluate_checkpoint(self.config, self.root, path, self.root / 'evaluation')

    def test_checkpoint_evaluator_rejects_wrong_preprocessing(self):
        from scripts.eval_classification import evaluate_checkpoint
        result = self.trainer().fit()
        altered = copy.deepcopy(self.config)
        altered['preprocessing']['image_size'] = [64, 64]
        with self.assertRaisesRegex(ValueError, 'preprocessing mismatch'):
            evaluate_checkpoint(altered, self.root, result['best_checkpoint_path'], self.root / 'evaluation')

    def test_independent_confusion_matrix_uses_true_rows_and_macro_averages(self):
        from scripts.eval_classification import independent_classification_metrics
        metrics = independent_classification_metrics([0, 0, 1], [0, 1, 1], 2, ['a', 'b'])
        self.assertEqual(metrics['confusion_matrix'], [[1, 0], [1, 1]])
        self.assertAlmostEqual(metrics['accuracy'], 2 / 3)
        self.assertAlmostEqual(metrics['precision'], .75)
        self.assertAlmostEqual(metrics['recall'], .75)
        self.assertAlmostEqual(metrics['macro_f1'], 2 / 3)


if __name__ == '__main__':
    unittest.main()
