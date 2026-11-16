import copy
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from torch import nn
from PIL import Image

from datasets.mixed_tongue import BoxTransform, MixedTongueDataset, mixed_collate, load_mixed_config
from models.mixed_tongue import MixedTongueModel
from trainers.mixed_tongue import MixedTrainer, mixed_loss, positive_set_loss, require_training_enabled
from scripts.run_mixed_tongue_comparison import aggregate, canonical_snapshot
from datasets.tonguexpert import file_digest
from scripts.export_shezhen_feature_labels import native_presence_labels


class TinyBackbone(nn.Module):
    feature_dim = 8

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 8)

    def forward_features(self, image):
        return self.encoder(image.mean((2, 3)))


class MixedTongueTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.tasks = {'color': {'classes': ['a', 'b']}}
        self.settings = {'class_loss_weight': 1., 'box_l1_weight': 5., 'box_giou_weight': 2.,
                         'phenotype_weight': 1., 'native_weight': 1.}

    def model(self):
        return MixedTongueModel(TinyBackbone(), {'color': 2}, 3, 4, 8, dropout=0.)

    def test_config_snapshot_survives_json_round_trip_of_native_numeric_category_ids(self):
        original = {'config': {'epochs': 20}, 'baseline': {'tasks': {}},
                    'annotation_policy': {'native_classes': {0: 'a', 18: 'b', 19: 'c'}}}
        saved = json.loads(json.dumps(original))
        self.assertEqual(canonical_snapshot(original['config'], original['baseline'], original['annotation_policy']), saved)
        changed = copy.deepcopy(original['annotation_policy'])
        changed['native_classes'][19] = 'different'
        self.assertNotEqual(canonical_snapshot(original['config'], original['baseline'], changed), saved)

    def batch(self, source):
        native = source == 'shezhen_datasets1'
        return {'image': torch.rand(1, 3, 12, 12), 'source_dataset': [source],
                'targets': torch.tensor([[-100 if native else 1]]),
                'objects': [{'labels': torch.tensor([1] if native else [], dtype=torch.long),
                             'boxes': torch.tensor([[.1, .2, .8, .9]] if native else []).reshape(-1, 4)}]}

    def test_flip_letterbox_uses_actual_rounded_dimensions_and_is_deterministic_in_validation(self):
        config = {'image_size': [10, 10], 'resize_mode': 'letterbox', 'normalize': False,
                  'augmentations': {'flip': True, 'rotation_degrees': 0}}
        image = Image.new('RGB', (20, 10))
        boxes = torch.tensor([[0., 0., 8., 6.]])
        transform = BoxTransform(config, training=True, flip_probability=1.)
        _, moved = transform(image, boxes)
        torch.testing.assert_close(moved, torch.tensor([[.6, .2, 1., .5]]))
        validation = BoxTransform(config, training=False, flip_probability=1.)
        a, unchanged = validation(image, boxes)
        b, again = validation(image, boxes)
        torch.testing.assert_close(unchanged, torch.tensor([[0., .2, .4, .5]]))
        self.assertTrue(torch.equal(a, b) and torch.equal(unchanged, again))
        config['augmentations']['rotation_degrees'] = 5
        with self.assertRaisesRegex(ValueError, 'rotation'):
            BoxTransform(config)

    def test_native_only_batch_has_encoder_and_aux_gradients_but_no_phenotype_gradient(self):
        model, batch = self.model(), self.batch('shezhen_datasets1')
        loss, details = mixed_loss(model(batch['image']), batch, ['color'], {'color': torch.ones(2)}, self.settings)
        loss.backward()
        self.assertGreater(float(model.backbone.encoder.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.native_classes.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.native_boxes.weight.grad.abs().sum()), 0.)
        self.assertIsNone(model.heads['color'].weight.grad)
        self.assertEqual(details['native_images'], 1)

    def test_phenotype_only_batch_leaves_auxiliary_heads_inactive(self):
        model, batch = self.model(), self.batch('TonguExpertDatabase')
        loss, _ = mixed_loss(model(batch['image']), batch, ['color'], {'color': torch.ones(2)}, self.settings)
        loss.backward()
        self.assertGreater(float(model.heads['color'].weight.grad.abs().sum()), 0.)
        self.assertIsNone(model.native_classes.weight.grad)
        self.assertIsNone(model.native_boxes.weight.grad)

    def test_matching_is_permutation_invariant_and_unmatched_queries_receive_no_background_loss(self):
        logits = torch.tensor([[5., -2., -1.], [-3., 4., -1.], [-3., -1., 5.]], requires_grad=True)
        boxes = torch.tensor([[.1, .1, .4, .4], [.5, .5, .9, .9], [.2, .6, .4, .8]], requires_grad=True)
        target = {'labels': torch.tensor([0, 1]), 'boxes': boxes.detach()[:2].clone()}
        loss, _ = positive_set_loss(logits, boxes, target, self.settings)
        changed = {'labels': target['labels'].flip(0), 'boxes': target['boxes'].flip(0)}
        reference, _ = positive_set_loss(logits, boxes, changed, self.settings)
        torch.testing.assert_close(loss, reference)
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[2], torch.zeros(3)))
        self.assertTrue(torch.equal(boxes.grad[2], torch.zeros(4)))
        with self.assertRaisesRegex(ValueError, 'queries'):
            positive_set_loss(logits[:1], boxes[:1], target, self.settings)

    def test_mixed_loss_routes_sources_and_rejects_cross_source_targets(self):
        left, right = self.batch('TonguExpertDatabase'), self.batch('shezhen_datasets1')
        batch = {key: torch.cat((left[key], right[key])) if isinstance(left[key], torch.Tensor)
                 else left[key] + right[key] for key in left}
        model = self.model()
        loss, details = mixed_loss(model(batch['image']), batch, ['color'], {'color': torch.ones(2)}, self.settings)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(details['phenotype_images'], 1)
        self.assertEqual(details['native_images'], 1)
        batch['targets'][1, 0] = 0
        with self.assertRaisesRegex(ValueError, 'source'):
            mixed_loss(model(batch['image']), batch, ['color'], {'color': torch.ones(2)}, self.settings)

    def test_loader_preserves_native_ids_ignores_ambiguous_labels_and_never_creates_negatives(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new('RGB', (100, 100)).save(root / 'a.png')
            (root / 'a.txt').write_text('9 .5 .5 .6 .4\n19 .5 .5 .5 .5\n')
            row = {'source_dataset': 'shezhen_datasets1', 'image_path': 'a.png', 'sample_id': 'a',
                   'split': 'train', 'yolo_annotation_path': 'a.txt', 'color': '-100'}
            dataset = MixedTongueDataset([row], ['color'], {'image_size': [16, 16]}, root, {9: 'white'}, [19], 4)
            sample = dataset[0]
            self.assertEqual(sample['objects']['labels'].tolist(), [0])
            self.assertEqual(sample['targets'].tolist(), [-100])
            self.assertEqual(mixed_collate([sample])['image'].shape, (1, 3, 16, 16))
            (root / 'a.txt').write_text('21 .5 .5 .6 .4\n')
            with self.assertRaisesRegex(ValueError, 'category'):
                dataset[0]

    def test_real_config_retains_training_barrier_and_no_cross_source_mapping(self):
        root = Path(__file__).resolve().parents[1]
        config, baseline, policy = load_mixed_config(root / 'configs/mixed_tongue_3000.yaml', root)
        self.assertEqual(len(baseline['models']), 4)
        self.assertEqual(policy['native_classes'][18], 'xinfeitu')
        self.assertEqual(policy['native_classes'][19], 'xinfeiao')
        self.assertNotIn(19, policy['ignored_native_ids'])
        self.assertTrue(all(value is None for value in policy['cross_source_mapping'].values()))
        with self.assertRaisesRegex(ValueError, 'disabled'):
            require_training_enabled(config, policy)
        changed = copy.deepcopy(config)
        changed.update(training_enabled=True, training_ready=True)
        # Native positive supervision does not require inventing clinical negatives or reannotation.
        require_training_enabled(changed, policy)
        unreviewed = dict(policy, source_dictionary_review_complete=False)
        with self.assertRaisesRegex(ValueError, 'review'):
            require_training_enabled(changed, unreviewed)
        unsafe_negative = dict(policy, unmatched_prediction_supervision='background')
        with self.assertRaisesRegex(ValueError, 'completeness review'):
            require_training_enabled(changed, unsafe_negative)
        changed.update(training_enabled='false', training_ready='false')
        with self.assertRaisesRegex(ValueError, 'disabled'):
            require_training_enabled(changed, policy)

    def test_native_features_are_decoded_in_their_own_namespace_without_inventing_negatives(self):
        names = {9: 'baitaishe', 18: 'xinfeitu', 19: 'xinfeiao'}
        values = native_presence_labels([(9, [0, 0, 1, 1]), (19, [0, 0, 1, 1])], names)
        self.assertEqual(values, {'baitaishe': 1, 'xinfeitu': -100, 'xinfeiao': 1})
        with self.assertRaisesRegex(ValueError, 'Undeclared'):
            native_presence_labels([(21, [0, 0, 1, 1])], names)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new('RGB', (100, 100)).save(root / 'a.png')
            (root / 'a.txt').write_text('18 .5 .5 .5 .5\n19 .4 .4 .2 .2\n')
            row = {'source_dataset': 'shezhen_datasets1', 'image_path': 'a.png', 'sample_id': 'a',
                   'split': 'train', 'yolo_annotation_path': 'a.txt', 'color': '-100'}
            dataset = MixedTongueDataset([row], ['color'], {'image_size': [16, 16]}, root,
                                        {18: 'xinfeitu', 19: 'xinfeiao'}, [], 4)
            self.assertEqual(dataset[0]['objects']['labels'].tolist(), [0, 1])

    def test_optimizer_groups_include_every_parameter_exactly_once(self):
        model = self.model()
        parameters = [id(parameter) for group in model.parameter_groups(1e-5, 1e-3) for parameter in group['params']]
        self.assertEqual(len(parameters), len(set(parameters)))
        self.assertEqual(set(parameters), {id(parameter) for parameter in model.parameters()})

    def test_invalid_targets_and_loss_weights_fail_before_matching(self):
        model, batch = self.model(), self.batch('shezhen_datasets1')
        output = model(batch['image'])
        for bad_box in ([.8, .1, .2, .9], [0., 0., float('nan'), 1.], [-.1, .1, .8, .9]):
            changed = copy.deepcopy(batch)
            changed['objects'][0]['boxes'] = torch.tensor([bad_box])
            with self.assertRaisesRegex(ValueError, 'boxes'):
                mixed_loss(output, changed, ['color'], {'color': torch.ones(2)}, self.settings)
        settings = dict(self.settings, native_weight=-1.)
        with self.assertRaisesRegex(ValueError, 'weights'):
            mixed_loss(output, batch, ['color'], {'color': torch.ones(2)}, settings)

    def test_synthetic_fit_reload_resume_and_primary_metrics_are_source_specific(self):
        # Entire fixture is synthetic; clinical review flags are not changed in project configs.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'weights.bin').write_bytes(b'synthetic-weight-fixture')
            rows = []
            for split in ('train', 'val'):
                for index, source in enumerate(['TonguExpertDatabase', 'TonguExpertDatabase', 'shezhen_datasets1']):
                    name = f'{split}{index}'
                    Image.new('RGB', (16, 16), (40 + index * 60, 50, 90)).save(root / (name + '.png'))
                    row = {'sample_id': name, 'image_path': name + '.png', 'source_dataset': source,
                           'split': split, 'color': str(index if index < 2 else -100)}
                    if source == 'shezhen_datasets1':
                        (root / (name + '.txt')).write_text('1 .5 .5 .6 .6\n')
                        row['yolo_annotation_path'] = name + '.txt'
                    rows.append(row)
            config = {'seed': 42, 'training_enabled': True, 'training_ready': True,
                      'preprocessing': {'image_size': [16, 16]}, 'adapter': dict(self.settings, num_queries=4),
                      'training': {'epochs': 2, 'batch_size': 2, 'precision': 'off', 'backbone_lr': .001,
                                   'head_lr': .01, 'weight_decay': 0., 'cosine_min_ratio': .1,
                                   'warmup_epochs': 0, 'num_workers': 0, 'grad_clip_norm': 1., 'resume_interval': 1}}
            baseline = {'tasks': self.tasks, 'models': {'test': 'weights.bin'}}
            policy = {'clinical_ontology_review_complete': True, 'annotation_completeness_confirmed': True,
                      'source_dictionary_review_complete': True, 'unmatched_prediction_supervision': 'ignore',
                      'native_classes': {0: 'a', 1: 'b', 2: 'c'}, 'ignored_native_ids': [19]}
            with patch('trainers.mixed_tongue.load_mixed_registry', return_value=(rows, {'manifest_sha256': 'synthetic'})), \
                    patch('trainers.mixed_tongue.build_mixed_model', side_effect=lambda *args: self.model()):
                trainer = MixedTrainer(config, baseline, policy, root, 'test', root / 'out', device='cpu')
                report = trainer.fit()
                self.assertEqual(report['val_samples'], 3)
                self.assertEqual(report['evaluation']['tasks']['color']['num_targets'], 2)
                self.assertEqual(report['evaluation']['native_auxiliary']['images'], 1)
                original = torch.load(root / 'out/best.pt', weights_only=True)
                trainer.load_resume(root / 'out/resume.pt')
                self.assertEqual(trainer.start_epoch, 3)
                restored = torch.load(root / 'out/best.pt', weights_only=True)
                self.assertEqual(restored['fingerprint'], original['fingerprint'])
                for name in original['model_state']:
                    torch.testing.assert_close(original['model_state'][name], restored['model_state'][name])
                config['training_enabled'] = False
                with self.assertRaisesRegex(ValueError, 'disabled'):
                    trainer.run_epoch(True)

    def test_formal_entrypoints_reject_disabled_configuration_without_creating_output(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'must_not_exist'
            for script, options in [('train_mixed_tongue.py', ['--model', 'resnet50']),
                                    ('run_mixed_tongue_comparison.py', [])]:
                result = subprocess.run([sys.executable, '-B', str(root / 'scripts' / script),
                                         '--output-dir', str(destination), *options], cwd=root, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('disabled', result.stderr)
                self.assertFalse(destination.exists())

    def test_aggregation_uses_only_primary_source_and_rejects_changed_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / 'resnet50'
            directory.mkdir()
            (directory / 'best.pt').write_bytes(b'synthetic')
            digest = file_digest(directory / 'best.pt')
            metrics = {'tasks': {'color': {'accuracy': .5, 'auc': .7, 'precision': .4,
                                         'recall': .6, 'macro_f1': .3, 'num_targets': 1}},
                       'primary_metric_source': 'TonguExpertDatabase'}
            report = {'status': 'completed', 'stage': 'mixed_features', 'model_name': 'resnet50',
                      'test_evaluated': False, 'fingerprint': 'fixture', 'evaluation': metrics,
                      'epochs': 1, 'history': [{'epoch': 1, 'train': {'num_samples': 2}, 'val': {'num_samples': 2}}],
                      'train_samples': 2, 'val_samples': 2, 'data_manifest_sha256': 'fixture',
                      'checkpoint_sha256': digest, 'primary_metric_source': 'TonguExpertDatabase',
                      'source_counts': {'TonguExpertDatabase/val': 1}}
            evaluation = {'checkpoint_reloaded': True, 'fingerprint': 'fixture', 'metrics': metrics,
                          'checkpoint_sha256': digest}
            (directory / 'report.json').write_text(json.dumps(report))
            (directory / 'evaluation.json').write_text(json.dumps(evaluation))
            (directory / 'val_predictions.csv').write_text('image_id,task,target,prediction\na,color,0,0\n')
            result = aggregate(root, ['resnet50'])
            self.assertEqual(result['summary'][0]['ACC'], .5)
            self.assertEqual(result['summary'][0]['source'], 'TonguExpertDatabase')
            with self.assertRaisesRegex(ValueError, 'trial duration'):
                aggregate(root, ['resnet50'], expected_epochs=20)
            with self.assertRaisesRegex(ValueError, 'pilot and formal'):
                aggregate(root, ['resnet50'], experiment_kind='pilot20')
            (directory / 'best.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
                aggregate(root, ['resnet50'])


if __name__ == '__main__':
    unittest.main()
