import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from PIL import Image
import torch
from torch import nn
import yaml

from datasets.mixed_tongue import TONGUEXPERT
from datasets.tonguexpert import file_digest
from models.mixed_tongue import MixedTongueModel
from trainers.independent_tongue import IndependentTrainer
from trainers.independent_formal import IndependentFormalTrainer, validate_promotion_settings
from scripts import run_independent_dataset_training as runner


class SmallEncoder(nn.Module):
    feature_dim = 8

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(3, 8)
        self.projection = nn.Linear(8, 8)

    def forward_features(self, image):
        return self.projection(self.encoder(image.mean((2, 3))))


class FormalContinuationTests(unittest.TestCase):
    def test_runtime_oom_restarts_both_sources_at_the_same_smaller_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {'output_dir': 'formal', 'models': ['test'], 'sources': ['TE', 'SZ']}
            calls = []
            def run(command, **kwargs):
                source = command[command.index('--source') + 1]
                batch = int(command[command.index('--batch-size') + 1])
                output = Path(command[command.index('--output-dir') + 1])
                calls.append((source, batch))
                if (source, batch) == ('SZ', 8):
                    return SimpleNamespace(returncode=42)
                (output / 'report.json').write_text(json.dumps({'source_initial_model_sha256': 'same'}))
                return SimpleNamespace(returncode=0)
            with patch.object(runner, 'ROOT', root), patch.object(runner, 'load_formal_config', return_value=(config, {}, {}, {}, {}, {})), \
                    patch.object(runner.subprocess, 'run', side_effect=run), patch('sys.argv', ['run_independent_dataset_training.py']):
                runner.main()
            self.assertEqual(calls, [('TE', 8), ('SZ', 8), ('TE', 4), ('SZ', 4)])
            result = json.loads((root / 'formal/test/pair_result.json').read_text())
            self.assertEqual(result['batch_size'], 4)
            self.assertTrue((root / 'formal/test/attempt01_batch8/TE/report.json').exists())

    def test_formal_config_uses_the_same_optimization_but_continues_to100(self):
        root = Path(__file__).resolve().parents[1]
        trial = yaml.safe_load((root / 'configs/independent_trial336_v1.yaml').read_text(encoding='utf-8'))
        formal = yaml.safe_load((root / 'configs/independent_formal336_v1.yaml').read_text(encoding='utf-8'))
        validate_promotion_settings(trial, formal)
        altered = copy.deepcopy(formal)
        altered['training']['batch_size'] = 4
        with self.assertRaisesRegex(ValueError, 'identical optimization'):
            validate_promotion_settings(trial, altered)
        altered = copy.deepcopy(formal)
        altered['preprocessing']['image_size'] = [224, 224]
        with self.assertRaisesRegex(ValueError, 'preprocessing'):
            validate_promotion_settings(trial, altered)

    def test_promotion_preserves_weights_momenta_step_counts_and_scheduler(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'weights.bin').write_bytes(b'synthetic')
            rows = []
            for split, count in [('train', 9), ('val', 2)]:
                for index in range(count):
                    name = f'{split}_{index}'
                    Image.new('RGB', (16, 16), (40 + 10 * index, 70, 90)).save(root / (name + '.png'))
                    rows.append({'sample_id': name, 'source_dataset': TONGUEXPERT, 'split': split,
                                 'image_path': name + '.png', 'color': str(index % 2)})
            trial = {'training_enabled': True, 'scope': 'independent_sources_trial', 'mixed_config': 'fixture', 'seed': 42,
                'models': ['test'], 'sources': [TONGUEXPERT], 'data_dir': 'fixture', 'output_dir': 'trial',
                'equal_samples': {'train': 9, 'val': 2}, 'preprocessing': {'image_size': [16, 16]},
                'training': {'epochs': 3, 'batch_size': 8, 'precision': 'off', 'warmup_epochs': 0, 'scheduler_horizon': 100,
                             'backbone_lr': .001, 'head_lr': .01, 'weight_decay': 0., 'cosine_min_ratio': .1,
                             'grad_clip_norm': 1., 'num_workers': 0}}
            mixed = {'adapter': {'num_queries': 4, 'class_loss_weight': 1., 'box_l1_weight': 5., 'box_giou_weight': 2.},
                     'preprocessing': trial['preprocessing']}
            baseline = {'tasks': {'color': {'classes': ['a', 'b']}}, 'models': {'test': 'weights.bin'}}
            policy = {'native_classes': {0: 'a', 1: 'b'}, 'ignored_native_ids': []}
            build = lambda *args: MixedTongueModel(SmallEncoder(), {'color': 2}, 2, 4, 8, dropout=0.)
            with patch('trainers.independent_tongue.prepare_independent_data', return_value=(rows, {'manifest_sha256': {TONGUEXPERT: 'fixture'}})), \
                    patch('trainers.independent_tongue.build_independent_model', side_effect=build):
                directory = root / 'trial/test' / TONGUEXPERT
                prior = IndependentTrainer(trial, mixed, baseline, policy, root, 'test', TONGUEXPERT, directory, 'cpu')
                prior.fit()
                audit = {'checks': [{'model': 'test', 'source': TONGUEXPERT, 'fingerprint': prior.fingerprint,
                    **{name + '_sha256': file_digest(directory / (name + ('.json' if name == 'report' else '.pt')))
                       for name in ('report', 'resume', 'best')}}]}
                formal = copy.deepcopy(trial)
                formal.update(scope='independent_sources_formal', output_dir='formal', checkpoints=[20, 100])
                formal['training']['epochs'] = 100
                trainer = IndependentFormalTrainer(formal, mixed, baseline, policy, root, 'test', TONGUEXPERT, root / 'formal', 'cpu')
                trainer.promote_trial(trial, audit)
                state = torch.load(directory / 'resume.pt', weights_only=True)
                self.assertEqual(trainer.start_epoch, 4)
                self.assertEqual(trainer.scheduler.last_epoch, 3)
                self.assertEqual(trainer.history, state['history'])
                for key, value in state['model_state'].items():
                    torch.testing.assert_close(trainer.model.state_dict()[key], value, rtol=0, atol=0)
                projection = trainer.model.backbone.projection.weight
                self.assertEqual(int(trainer.optimizer.state[projection]['step']), 6)
                trainer.current_epoch = 4
                trainer.run_epoch(True)
                self.assertEqual(int(trainer.optimizer.state[projection]['step']), 8)
                self.assertFalse(trainer.metadata['capacity_trial_only'])
                self.assertEqual(trainer.metadata['promoted_trial_epochs'], 3)


if __name__ == '__main__':
    unittest.main()
