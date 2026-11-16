import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from PIL import Image
from torchvision.models.vision_transformer import VisionTransformer

from datasets.independent_tongue import equal_source_rows, validate_equal_rows, load_independent_config, prepare_independent_data
from datasets.mixed_tongue import TONGUEXPERT, SHEZHEN
from models.independent_tongue import adapt_vit_resolution
from models.mixed_tongue import MixedTongueModel
from trainers.independent_tongue import IndependentTrainer


class TinyBackbone(nn.Module):
    feature_dim = 8

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 8)

    def forward_features(self, image):
        return self.encoder(image.mean((2, 3)))


class IndependentTrialTests(unittest.TestCase):
    def test_registered_trial_limits_real_training_to_three_epochs_batch8_and336(self):
        root = Path(__file__).resolve().parents[1]
        config, mixed, _, _ = load_independent_config(root / 'configs/independent_trial336_v1.yaml', root)
        self.assertEqual(config['equal_samples'], {'train': 1284, 'val': 143})
        self.assertEqual(config['training']['batch_size'], 8)
        self.assertEqual(config['training']['epochs'], 3)
        self.assertEqual(config['training']['warmup_epochs'], 0)
        self.assertEqual(mixed['preprocessing']['image_size'], [336, 336])

    def test_selection_has_equal_counts_preserves_groups_and_rejects_leakage(self):
        rows, features = [], []
        for source in (TONGUEXPERT, SHEZHEN):
            for split in ('train', 'val'):
                for index in range(6 if source == SHEZHEN else 4):
                    name = f'{source}_{split}_{index}'
                    row = {'sample_id': name, 'source_dataset': source, 'split': split, 'group_id': name,
                           'sha256': name, 'pixel_sha256': name}
                    rows.append(row)
                    if source == SHEZHEN:
                        features.append({'sample_id': name, 'native_positive_names': json.dumps(['a' if index % 2 else 'b'])})
        selected = equal_source_rows(rows, features, {'train': 4, 'val': 4}, 42)
        self.assertEqual(len(selected), 16)
        broken = copy.deepcopy(selected)
        next(row for row in broken if row['split'] == 'val')['group_id'] = broken[0]['group_id']
        with self.assertRaisesRegex(ValueError, 'leakage'):
            validate_equal_rows(broken, {'train': 4, 'val': 4})

    def test_vit_resolution_adapter_preserves_class_position_and_supports_real_backward(self):
        torch.set_num_threads(1)
        backbone = nn.Module()
        backbone.vit = VisionTransformer(image_size=32, patch_size=16, num_layers=1, num_heads=2,
                                        hidden_dim=16, mlp_dim=32, num_classes=2)
        original = backbone.vit.encoder.pos_embedding.detach().clone()
        adapt_vit_resolution(backbone, 48)
        self.assertEqual(backbone.vit.encoder.pos_embedding.shape, (1, 10, 16))
        torch.testing.assert_close(backbone.vit.encoder.pos_embedding[:, :1], original[:, :1], rtol=0, atol=0)
        backbone.vit(torch.rand(2, 3, 48, 48)).sum().backward()
        self.assertIsNotNone(backbone.vit.encoder.pos_embedding.grad)
        with self.assertRaises(ValueError):
            adapt_vit_resolution(backbone, 47)

    def test_provenance_uses_original_registry_group_when_manifest_adds_a_namespace(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows, native, features, te = [], [], [], []
            for source in (TONGUEXPERT, SHEZHEN):
                for split in ('train', 'val'):
                    name = f'{source}_{split}'
                    row = {'sample_id': name, 'source_dataset': source, 'split': split, 'group_id': 'manifest:' + name,
                           'image_path': name, 'sha256': name, 'pixel_sha256': name}
                    rows.append(row)
                    if source == SHEZHEN:
                        native.append({'sample_id': name, 'group_id': 'registry:' + name, 'source_split': split, 'pixel_sha256': name})
                        features.append({'sample_id': name, 'native_positive_names': '["a"]'})
                    else:
                        te.append(row)
            files = {'features.csv': features, 'te.csv': te, 'sz.csv': native}
            mixed = {'source_feature_manifest': 'features.csv', 'tonguexpert_parent': 'te.csv', 'shezhen_registry': 'sz.csv'}
            config = {'data_dir': 'prepared', 'equal_samples': {'train': 1, 'val': 1}, 'seed': 42}
            with patch('datasets.independent_tongue.load_mixed_registry', return_value=(rows, {'manifest_sha256': 'parent'})), \
                    patch('datasets.independent_tongue.read_csv', side_effect=lambda path: files[Path(path).name]), \
                    patch('datasets.independent_tongue.image_hashes', side_effect=lambda path: (Path(path).name, Path(path).name)):
                result, metadata = prepare_independent_data(config, mixed, {}, root)
            self.assertEqual(len(result), 4)
            self.assertTrue(metadata['source_groups_preserved'])

    def test_real_loader_source_only_objectives_full_exposure_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'weights.bin').write_bytes(b'fixture')
            rows = []
            for source in (TONGUEXPERT, SHEZHEN):
                for split, count in [('train', 9), ('val', 2)]:
                    for index in range(count):
                        name = f'{source}_{split}_{index}'
                        Image.new('RGB', (16, 16), (30 + index * 10, 80, 90)).save(root / (name + '.png'))
                        row = {'sample_id': name, 'source_dataset': source, 'split': split,
                               'image_path': name + '.png', 'color': str(index % 2) if source == TONGUEXPERT else '-100'}
                        if source == SHEZHEN:
                            (root / (name + '.txt')).write_text('1 .5 .5 .6 .6\n')
                            row['yolo_annotation_path'] = name + '.txt'
                        rows.append(row)
            settings = {'num_queries': 4, 'class_loss_weight': 1., 'box_l1_weight': 5., 'box_giou_weight': 2.}
            config = {'training_enabled': True, 'seed': 42, 'training': {'batch_size': 8, 'epochs': 2, 'precision': 'off',
                'warmup_epochs': 0, 'scheduler_horizon': 100, 'backbone_lr': .001, 'head_lr': .01,
                'weight_decay': 0., 'cosine_min_ratio': .1, 'grad_clip_norm': 1., 'num_workers': 0}}
            mixed = {'adapter': settings, 'preprocessing': {'image_size': [16, 16]}}
            baseline = {'tasks': {'color': {'classes': ['a', 'b']}}, 'models': {'test': 'weights.bin'}}
            policy = {'native_classes': {0: 'a', 1: 'b'}, 'ignored_native_ids': []}
            build = lambda *args: MixedTongueModel(TinyBackbone(), {'color': 2}, 2, 4, 8, dropout=0.)
            metadata = {'manifest_sha256': {TONGUEXPERT: 'a', SHEZHEN: 'b'}}
            for source in (TONGUEXPERT, SHEZHEN):
                with patch('trainers.independent_tongue.prepare_independent_data', return_value=(rows, metadata)), \
                        patch('trainers.independent_tongue.build_independent_model', side_effect=build):
                    trainer = IndependentTrainer(config, mixed, baseline, policy, root, 'test', source, root / source, device='cpu')
                    report = trainer.fit()
                    self.assertEqual([item['train']['num_samples'] for item in report['history']], [9, 9])
                    self.assertEqual([item['train']['optimizer_steps'] for item in report['history']], [2, 2])
                    self.assertTrue(report['inactive_heads_unchanged'])
                    self.assertEqual(bool(report['evaluation']['tasks']), source == TONGUEXPERT)
                    self.assertEqual(report['evaluation']['native_auxiliary']['images'], 2 if source == SHEZHEN else 0)
                    trainer.load_resume(trainer.output / 'resume.pt')
                    self.assertEqual(trainer.start_epoch, 3)


if __name__ == '__main__':
    unittest.main()
