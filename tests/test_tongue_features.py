"""Feature-only scope, checkpoint compatibility and prediction contracts."""
import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from models.tongue_features import (describe_predictions, load_feature_model, phenotype_protocol,
                                    validate_feature_checkpoint)
from models.tongue_transfer import TongueTransferModel, create_backbone
from scripts.run_tongue_feature_comparison import aggregate_features, run, validate_completed_report

ROOT = Path(__file__).resolve().parents[1]


class TongueFeatureTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / 'configs/tongue_features.yaml').read_text(encoding='utf-8'))
        torch.set_num_threads(1)

    def test_default_comparison_routes_only_to_features(self):
        from scripts.run_transfer_comparison import main
        with patch.object(sys, 'argv', ['run_transfer_comparison.py', '--aggregate-only']), \
                patch('scripts.run_tongue_feature_comparison.run') as feature_run, \
                patch('scripts.run_transfer_comparison.aggregate') as legacy:
            main()
        feature_run.assert_called_once_with(None, None, None, False, True)
        legacy.assert_not_called()

    def test_feature_config_contains_no_constitution_training_parameters(self):
        self.assertEqual(self.config['scope'], 'phenotype')
        self.assertFalse(any(key.startswith('constitution_') for key in self.config['training']))
        old = yaml.safe_load((ROOT / 'configs/transfer_comparison.yaml').read_text(encoding='utf-8'))
        legacy = yaml.safe_load((ROOT / 'configs/tongue_features_legacy_v2.yaml').read_text(encoding='utf-8'))
        for model in self.config['models']:
            self.assertEqual(phenotype_protocol(old, model), phenotype_protocol(legacy, model))
            self.assertNotEqual(phenotype_protocol(old, model), phenotype_protocol(self.config, model))
        changed = copy.deepcopy(self.config)
        changed['preprocessing']['normalize'] = False
        self.assertNotEqual(phenotype_protocol(changed, 'resnet50'), phenotype_protocol(old, 'resnet50'))

    def test_feature_config_rejects_explicit_constitution_training(self):
        from scripts.train_transfer_stage import main
        with tempfile.TemporaryDirectory() as temporary, patch.object(sys, 'argv',
                ['train_transfer_stage.py', '--config', str(ROOT / 'configs/tongue_features.yaml'),
                 '--model', 'resnet50', '--stage', 'constitution', '--output-dir', temporary]):
            with self.assertRaisesRegex(ValueError, 'cannot train constitution'):
                main()

    def test_legacy_scope_rejects_feature_only_config(self):
        from scripts.run_transfer_comparison import main
        with patch.object(sys, 'argv', ['run_transfer_comparison.py', '--scope', 'transfer',
                                        '--config', str(ROOT / 'configs/tongue_features.yaml'), '--aggregate-only']):
            with self.assertRaisesRegex(ValueError, 'cannot run the legacy'):
                main()

    def test_constitution_and_smoke_checkpoints_are_rejected(self):
        state = {'stage': 'phenotype', 'model_name': 'resnet50', 'task_definitions': self.config['tasks'], 'smoke_test': False}
        validate_feature_checkpoint(state, self.config, 'resnet50')
        for updates in ({'stage': 'constitution'}, {'model_name': 'vit_b_16'}, {'smoke_test': True},
                        {'task_definitions': {'constitution': {'classes': ['a', 'b']}}}):
            with self.assertRaises(ValueError):
                validate_feature_checkpoint({**state, **updates}, self.config, 'resnet50')

    def test_prediction_has_only_feature_labels_and_normalized_probabilities(self):
        outputs = {name: torch.tensor([[float(index) for index in range(len(spec['classes']))]])
                   for name, spec in self.config['tasks'].items()}
        result = describe_predictions(outputs, self.config)
        self.assertEqual(set(result), set(self.config['tasks']))
        self.assertNotIn('constitution', result)
        for task, value in result.items():
            self.assertEqual(value['prediction'], self.config['tasks'][task]['classes'][-1])
            self.assertAlmostEqual(sum(value['probabilities'].values()), 1., places=6)
        outputs['fissure'][0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Invalid logits'):
            describe_predictions(outputs, self.config)

    def test_feature_checkpoint_loads_without_imagenet_weights_and_checks_preprocessing(self):
        config = copy.deepcopy(self.config)
        config['models'] = {'simple_cnn': None}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            stage = directory / 'simple_cnn/phenotype'
            stage.mkdir(parents=True)
            (directory / 'config_snapshot.json').write_text(json.dumps(config))
            model = TongueTransferModel(create_backbone('simple_cnn', None, config['feature_dim'], False),
                                        {name: len(spec['classes']) for name, spec in config['tasks'].items()}, config['dropout'])
            checkpoint = stage / 'best.pt'
            torch.save({'stage': 'phenotype', 'model_name': 'simple_cnn', 'smoke_test': False,
                        'task_definitions': config['tasks'], 'model_state': model.state_dict()}, checkpoint)
            restored, _ = load_feature_model(config, 'simple_cnn', checkpoint)
            self.assertFalse(restored.training)
            self.assertEqual(set(restored(torch.randn(1, 3, 32, 32))), set(config['tasks']))
            config['preprocessing']['mean'][0] = 0.
            with self.assertRaisesRegex(ValueError, 'protocol differs'):
                load_feature_model(config, 'simple_cnn', checkpoint)

    def test_legacy_config_cannot_overwrite_historical_comparison(self):
        with self.assertRaisesRegex(ValueError, 'scope: phenotype'):
            run(ROOT / 'configs/transfer_comparison.yaml', aggregate_only=True)

    def test_feature_aggregation_preserves_task_averages_and_rejects_different_targets(self):
        models = ['resnet50', 'convnext_tiny']
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for model in models:
                directory = root / model / 'phenotype'
                directory.mkdir(parents=True)
                values = {name: {'accuracy': .8, 'auc': .9, 'precision': .7, 'recall': .6, 'macro_f1': .5,
                                 'num_targets': 3} for name in self.config['tasks']}
                metrics = {'tasks': values, 'macro_f1': .5, 'num_samples': 3}
                report = {'status': 'completed', 'stage': 'phenotype', 'model_name': model, 'smoke_test': False,
                          'epochs': 100, 'best_epoch': 7, 'train_samples': 4, 'val_samples': 3,
                          'task_definitions': self.config['tasks'], 'evaluation': metrics, 'data_manifest_sha256': 'fixed',
                          'history': [{'epoch': index, 'train': {'num_samples': 4}, 'val': {'num_samples': 3}}
                                      for index in range(1, 101)]}
                (directory / 'report.json').write_text(json.dumps(report))
                (directory / 'evaluation.json').write_text(json.dumps({'metrics': metrics, 'checkpoint_reloaded': True}))
                with (directory / 'val_predictions.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=['image_id', 'task', 'target'])
                    writer.writeheader()
                    writer.writerows({'image_id': str(index), 'task': task, 'target': index % 2}
                                     for index in range(3) for task in self.config['tasks'])
            result = aggregate_features(root, models, self.config)
            self.assertEqual(result['scope'], 'phenotype')
            self.assertEqual(len(result['phenotype_metrics']), 8)
            self.assertAlmostEqual(result['feature_summary'][0]['F1-score'], .5)
            self.assertNotIn('constitution_metrics', result)
            altered = root / 'convnext_tiny/phenotype/val_predictions.csv'
            altered.write_text(altered.read_text().replace('0,coating_color,0', '0,coating_color,1'))
            with self.assertRaisesRegex(ValueError, 'different manually observed'):
                aggregate_features(root, models, self.config)


if __name__ == '__main__':
    unittest.main()
