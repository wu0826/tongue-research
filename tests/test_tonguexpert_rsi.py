import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from datasets.tonguexpert_rsi import RSIDataset, assert_disjoint, grouped_folds
from evaluators.tonguexpert_rsi import (aggregate, candidate, combinations, compare, choose_search, apply_candidate)
from models.tongue_transfer import TongueTransferModel
from trainers.tonguexpert_rsi import EMA, RSITrainer, masked_ce
from scripts.verify_tonguexpert_rsi import audit_predictions, bootstrap, compare_probabilities
from scripts.run_tonguexpert_rsi import freeze_record, case_rows


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.projection, self.feature_dim = nn.Linear(4, 4), 4

    def forward_features(self, image):
        return self.projection(self.encoder(image))


TASKS = {'a': {'classes': ['x', 'y']}, 'b': {'classes': ['x', 'y']}}
RULES = {'minimum_accuracy_gain': .01, 'minimum_winning_folds': 2, 'minimum_macro_f1_gain': 0.,
         'maximum_task_recall_drop': .03, 'max_combinations': 2,
         'confirmation_minimum_accuracy_gain': 0., 'confirmation_minimum_winning_seeds': 2}


def row(index, split='train', group=None):
    return {'sample_id': str(index), 'image_path': str(index) + '.png', 'sha256': str(index),
            'pixel_sha256': str(index), 'group_id': str(index) if group is None else group,
            'split': split, 'a': index % 2, 'b': (index // 2) % 2}


def score(accuracy, recall=.8, pair=1, f1=.8):
    return {'pairing': pair, 'metrics': {'ACC': accuracy, 'F1-score': f1}, 'tasks': {'a': {'recall': recall}}}


class RSITests(unittest.TestCase):
    def test_immutable_pretraining_records_preserve_first_timestamp(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'decision.json'
            freeze_record(path, {'created': 'before_training', 'id': 'A'}, ('created',))
            kept = freeze_record(path, {'created': 'after_resume', 'id': 'A'}, ('created',))
            self.assertEqual(kept['created'], 'before_training')
            with self.assertRaises(ValueError):
                freeze_record(path, {'created': 'later', 'id': 'B'}, ('created',))

    def test_training_case_selector_cannot_expose_test(self):
        rows = [row(0), row(20, 'val'), row(99, 'test')]
        train, val, _ = case_rows(rows, [], 'confirmation', 0)
        self.assertEqual([r['split'] for r in train], ['train'])
        self.assertEqual([r['split'] for r in val], ['val'])
        with self.assertRaises(ValueError):
            case_rows(rows, [], 'test', 0)

    def test_unknown_has_zero_gradient_and_epsilon_zero_matches_baseline(self):
        outputs = {t: torch.randn(4, 2, requires_grad=True) for t in TASKS}
        targets = torch.tensor([[0, -100], [1, 0], [-100, 1], [1, -100]])
        weights = {'a': torch.tensor([1., 2.]), 'b': torch.tensor([2., 1.])}
        expected = torch.stack([F.cross_entropy(outputs['a'][[0, 1, 3]], targets[[0, 1, 3], 0], weight=weights['a']),
                                F.cross_entropy(outputs['b'][[1, 2]], targets[[1, 2], 1], weight=weights['b'])]).mean()
        self.assertTrue(torch.equal(masked_ce(outputs, targets, TASKS, weights), expected))
        masked_ce(outputs, targets, TASKS, weights, .05).backward()
        self.assertEqual(float(outputs['a'].grad[2].abs().sum()), 0.)
        self.assertEqual(float(outputs['b'].grad[[0, 3]].abs().sum()), 0.)

    def test_weighted_smoothing_matches_hand_formula(self):
        logits = torch.tensor([[.2, -.4], [.7, .1]], requires_grad=True)
        targets, weight, epsilon = torch.tensor([[0], [1]]), torch.tensor([2., 3.]), .05
        smoothed = F.one_hot(targets[:, 0], 2) * (1 - epsilon) + epsilon / 2
        expected = -(smoothed * weight * logits.log_softmax(-1)).sum() / weight[targets[:, 0]].sum()
        actual = masked_ce({'a': logits}, targets, ['a'], {'a': weight}, epsilon)
        self.assertTrue(torch.allclose(actual, expected))

    def test_missing_task_is_skipped_but_missing_whole_batch_rejected(self):
        outputs = {t: torch.randn(2, 2, requires_grad=True) for t in TASKS}
        weight = {t: torch.ones(2) for t in TASKS}
        target = torch.tensor([[0, -100], [1, -100]])
        self.assertTrue(torch.equal(masked_ce(outputs, target, TASKS, weight), F.cross_entropy(outputs['a'], target[:, 0])))
        with self.assertRaises(ValueError):
            masked_ce(outputs, torch.full((2, 2), -100), TASKS, weight)

    def test_ema_update_and_buffers_are_exact_and_resumeable(self):
        model = nn.BatchNorm1d(2)
        ema = EMA(model, .9)
        with torch.no_grad():
            model.weight.fill_(3)
            model.num_batches_tracked.fill_(7)
            model.running_mean.fill_(5)
        ema.update(model)
        self.assertTrue(torch.allclose(ema.model.weight, torch.full((2,), 1.2)))
        self.assertEqual(int(ema.model.num_batches_tracked), 7)
        self.assertTrue(torch.equal(ema.model.running_mean, model.running_mean))
        other = EMA(model, .9)
        other.model.load_state_dict(ema.model.state_dict())
        other.updates = ema.updates
        other.update(model)
        ema.update(model)
        self.assertTrue(torch.equal(other.model.weight, ema.model.weight))
        self.assertEqual(other.updates, 2)

    def test_group_folds_are_reproducible_complete_and_not_split(self):
        rows = [row(i, group=str(i // 2)) for i in range(72)]
        a, b = grouped_folds(rows, TASKS, 3, 42), grouped_folds(rows, TASKS, 3, 42)
        self.assertEqual(a, b)
        for group in {r['group_id'] for r in rows}:
            self.assertEqual(len({r['fold'] for r in a if r['group_id'] == group}), 1)
        self.assertEqual({r['sample_id'] for r in a}, {r['sample_id'] for r in rows})

    def test_leakage_and_unreviewed_candidates_rejected(self):
        with self.assertRaises(ValueError):
            assert_disjoint([row(1)], [row(2, group='1')])
        with self.assertRaises(ValueError):
            candidate('fake', {'test_threshold': .2})

    def test_ACC_is_primary_F1_is_guard_and_recall_is_guard(self):
        baseline = [score(.8)] * 3
        result = compare([score(.82)] * 3, baseline, RULES)
        self.assertTrue(result['accepted'])
        self.assertFalse(compare([score(.82, f1=.7)] * 3, baseline, RULES)['accepted'])
        self.assertFalse(compare([score(.82, recall=.75)] * 3, baseline, RULES)['accepted'])
        self.assertFalse(compare([score(.805)] * 3, baseline, RULES)['accepted'])
        with self.assertRaises(ValueError):
            compare([score(.9, pair=2)] * 3, baseline, RULES)

    def test_combinations_only_positive_guarded_factors_and_bounded(self):
        results = []
        for i, (key, gain) in enumerate([('head_lr', .03), ('dropout', .02), ('weight_decay', .005), ('ema_decay', -.1)]):
            decision = compare([score(.8 + gain)] * 3, [score(.8)] * 3, RULES)
            results.append({'proposal': candidate(str(i), {key: .2}), 'decision': decision})
        proposals = combinations(results, RULES)
        self.assertEqual([len(p['overrides']) for p in proposals], [2, 3])
        self.assertNotIn('ema_decay', proposals[-1]['overrides'])
        self.assertEqual(choose_search(results)['id'], '0')
        self.assertEqual(choose_search([])['id'], 'baseline')

    def test_four_task_accuracy_is_unweighted_task_mean_not_pooled_targets(self):
        metrics = {t: {'accuracy': value, 'auc': .8, 'precision': .8, 'recall': .8, 'macro_f1': .8}
                   for t, value in zip(['a', 'b', 'c', 'd'], [1., 0., 1., 0.])}
        self.assertEqual(aggregate(metrics)['ACC'], .5)
        metrics['a']['auc'] = None
        self.assertIsNone(aggregate(metrics)['AUC'])

    def test_candidate_config_does_not_mutate_baseline(self):
        config = {'training': {'head_lr': .001}, 'preprocessing': {'augmentations': {'rotation_degrees': 0}}}
        changed = apply_candidate(config, candidate('F', {'rotation_degrees': 5}))
        self.assertEqual(config['preprocessing']['augmentations']['rotation_degrees'], 0)
        self.assertEqual(changed['preprocessing']['augmentations']['rotation_degrees'], 5)

    def test_prediction_audit_checks_sparse_coverage_and_probabilities(self):
        rows = [row(0), row(1)]
        rows[0]['b'] = -100
        records = [{'image_id': r['sample_id'], 'task': t, 'target': int(r[t]), 'probability_0': .6, 'probability_1': .4}
                   for r in rows for t in TASKS if int(r[t]) >= 0]
        audit_predictions(records, rows, TASKS)
        with self.assertRaises(ValueError):
            audit_predictions(records + records[:1], rows, TASKS)
        bad = copy.deepcopy(records)
        bad[0]['probability_0'] = .7
        with self.assertRaises(ValueError):
            compare_probabilities(records, bad, TASKS)
        first, second = bootstrap(records, rows, TASKS, 30, 42), bootstrap(records, rows, TASKS, 30, 42)
        self.assertEqual(first, second)

    def test_full_trainer_resume_preserves_online_EMA_optimizer_schedule_and_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train, val = [row(i) for i in range(9)], [row(i, 'val') for i in range(20, 24)]
            for r in train + val:
                Image.new('RGB', (16, 16), (int(r['sample_id']) * 5, 50, 100)).save(root / r['image_path'])
            config = {'training': {'batch_size': 8, 'epochs': 2, 'precision': 'off', 'backbone_lr': .001,
                       'head_lr': .01, 'weight_decay': .001, 'dropout': .1, 'label_smoothing': .05,
                       'ema_decay': .9, 'scheduler_horizon': 100, 'cosine_min_ratio': .1,
                       'grad_clip_norm': 1., 'num_workers': 0},
                      'preprocessing': {'image_size': [16, 16], 'augmentations': {'flip': True}}}
            baseline = {'tasks': TASKS}
            def build(c, *args):
                return TongueTransferModel(TinyBackbone(), {'a': 2, 'b': 2}, c['training']['dropout'])
            with patch('trainers.tonguexpert_rsi.build_model', side_effect=build):
                full = RSITrainer(config, baseline, root, train, val, 'tiny', 42, root / 'full', 'p', 'test', 'cpu')
                full_report = full.fit()
                part = RSITrainer(config, baseline, root, train, val, 'tiny', 42, root / 'part', 'p', 'test', 'cpu')
                part.fit(stop_after=1)
                resumed = RSITrainer(config, baseline, root, train, val, 'tiny', 42, root / 'part', 'p', 'test', 'cpu')
                resumed.resume(root / 'part/resume.pt')
                resumed_report = resumed.fit()
                self.assertEqual(full_report['metrics'], resumed_report['metrics'])
                self.assertEqual(full_report['history'], resumed_report['history'])
                self.assertEqual(full_report['steps'], 4)
                self.assertEqual(full_report['ema_updates'], 4)
                self.assertEqual(full_report['ema_bn_train_images'], 9)
                a = torch.load(root / 'full/epoch100.pt', weights_only=True)['model_state']
                b = torch.load(root / 'part/epoch100.pt', weights_only=True)['model_state']
                self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
                self.assertEqual(full_report['history'][0]['train']['num_samples'], 9)
                with self.assertRaises(ValueError):
                    RSITrainer(config, baseline, root, val, train, 'tiny', 42, root / 'invalid', 'p', 'test', 'cpu')


if __name__ == '__main__':
    unittest.main()
