import copy
from pathlib import Path
import unittest

import torch
import yaml

from evaluators.linear_probe import feature_scaler, fit_probe, predict_probe


class FrozenLinearProbeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_scaler_uses_train_only_and_does_not_amplify_constant_channels(self):
        train = torch.tensor([[0., 1., 2.], [2., 1., 4.], [4., 1., 6.]])
        mean, scale = feature_scaler(train)
        self.assertEqual(float(scale[1]), 1.)
        transformed = (train - mean) / scale
        torch.testing.assert_close(transformed.mean(0), torch.zeros(3), atol=1e-6, rtol=0)
        torch.testing.assert_close(transformed[:, [0, 2]].std(0, unbiased=False), torch.ones(2))
        validation = torch.tensor([[999., 1., 999.]])
        validation = (validation - mean) / scale
        self.assertTrue(torch.isfinite(validation).all())
        self.assertEqual(float(validation[0, 1]), 0.)
        torch.testing.assert_close(mean, train.mean(0), rtol=0, atol=0)

    def test_heads_are_repeatable_sparse_targets_are_masked_and_features_have_no_grad(self):
        features = torch.arange(36, dtype=torch.float32).reshape(9, 4).requires_grad_()
        targets = torch.tensor([[0, 0], [1, -100], [0, 1], [1, 0], [0, -100], [1, 1], [0, 0], [1, 1], [0, 1]])
        tasks = {'a': {'classes': ['x', 'y']}, 'b': {'classes': ['x', 'y']}}
        config = {'seed': 42, 'batch_size': 8, 'head_epochs': 2, 'head_lr': .001, 'weight_decay': .0001,
                  'cosine_min_ratio': .1, 'grad_clip_norm': 1., 'constant_feature_epsilon': 1e-6}
        first, _ = fit_probe(features, targets, tasks, config)
        second, _ = fit_probe(features, targets, tasks, config)
        self.assertEqual(first['initial_head_sha256'], second['initial_head_sha256'])
        self.assertEqual(first['optimizer_steps'], 4)
        self.assertEqual([row['images'] for row in first['history']], [9, 9])
        self.assertIsNone(features.grad)
        for key, value in first['head_state'].items():
            torch.testing.assert_close(value, second['head_state'][key], rtol=0, atol=0)
        before = copy.deepcopy(first['head_state'])
        metrics, predictions = predict_probe(first, features[:3], targets[:3], ['a', 'b', 'c'], tasks)
        self.assertEqual(metrics['num_samples'], 3)
        self.assertEqual(metrics['known_targets'], 5)
        self.assertTrue(all(row['target'] >= 0 for row in predictions))
        for key, value in before.items():
            torch.testing.assert_close(value, first['head_state'][key], rtol=0, atol=0)

    def test_common_task_protocol_locks_fixed100_features_and_fixed20_batch8_heads(self):
        root = Path(__file__).resolve().parents[1]
        config = yaml.safe_load((root / 'configs/independent_linear_probe_v1.yaml').read_text(encoding='utf-8'))
        self.assertFalse(config['encoder_training_enabled'])
        self.assertEqual(config['source_checkpoint'], 'epoch100')
        self.assertEqual(config['feature_layer'], 'encoder_penultimate_before_projection')
        self.assertEqual(config['head_epochs'], 20)
        self.assertEqual(config['batch_size'], 8)
        self.assertEqual(config['validation_selection'], 'none_fixed_terminal_epoch')


if __name__ == '__main__':
    unittest.main()
