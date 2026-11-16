"""Behavior checks for recovery and probability metrics used in the comparison."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from evaluators.probability_metrics import probability_metrics
from scripts.run_transfer_comparison import OOM_EXIT_CODE, run_with_oom_retry
from trainers.transfer_trainer import TransferTrainer


class TransferExecutionTests(unittest.TestCase):
    def test_oom_halves_batch_and_requests_resume(self):
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return SimpleNamespace(returncode=OOM_EXIT_CODE if len(calls) == 1 else 0)
        with tempfile.TemporaryDirectory() as temporary:
            attempts = run_with_oom_retry(['worker'], temporary, 8, 1, run)
        self.assertEqual([item['batch_size'] for item in attempts], [8, 4])
        self.assertTrue(all('--resume' in command for command in calls))

    def test_non_oom_error_and_minimum_batch_fail_without_retry(self):
        for exit_code, batch in ((1, 8), (OOM_EXIT_CODE, 1)):
            calls = []
            def run(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(returncode=exit_code)
            with tempfile.TemporaryDirectory() as temporary:
                with self.assertRaisesRegex(RuntimeError, 'Stage failed'):
                    run_with_oom_retry(['worker'], temporary, batch, 1, run)
            self.assertEqual(len(calls), 1)

    def test_metrics_agree_with_independent_sklearn_reference(self):
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
        rng = np.random.RandomState(17)
        truth = np.tile(np.arange(3), 20)
        probabilities = rng.uniform(.01, 1, (60, 3))
        probabilities /= probabilities.sum(1, keepdims=True)
        result = probability_metrics(truth, probabilities, ['a', 'b', 'c'])
        predictions = probabilities.argmax(1)
        precision, recall, f1, _ = precision_recall_fscore_support(truth, predictions, average='macro', zero_division=0)
        for key, expected in [('accuracy', accuracy_score(truth, predictions)), ('precision', precision),
                              ('recall', recall), ('macro_f1', f1),
                              ('auc', roc_auc_score(truth, probabilities, multi_class='ovr', average='macro'))]:
            self.assertAlmostEqual(result[key], expected, places=12)

    def test_resume_restores_matching_best_and_optimizer_then_finishes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = []
            for index in range(8):
                path = root / f'{index}.png'
                Image.new('RGB', (32, 32), (index * 25, 40, 150)).save(path)
                rows.append({'group_id': str(index), 'image_path': str(path), 'a': index % 2,
                             'split': 'train' if index < 4 else 'val'})
            config = {'seed': 42, 'models': {'simple_cnn': None}, 'feature_dim': 8, 'dropout': .1,
                      'preprocessing': {'image_size': [32, 32]},
                      'training': {'precision': 'off', 'batch_size': 2, 'phenotype_epochs': 2,
                                   'phenotype_head_lr': .001, 'backbone_lr': .0001, 'weight_decay': .0001,
                                   'cosine_min_ratio': .1, 'warmup_epochs': 0, 'num_workers': 0,
                                   'grad_clip_norm': 1., 'resume_interval': 1}}
            data = (rows, {'a': {'classes': ['x', 'y']}}, {'manifest_sha256': 'fixture'})
            output = root / 'run'
            with patch('trainers.transfer_trainer.build_stage_data', return_value=data):
                original = TransferTrainer(config, root, 'simple_cnn', 'phenotype', output, device='cpu')
                original.current_epoch = 1
                train, _ = original.run_epoch(True)
                val, _ = original.run_epoch(False)
                original.history = [{'epoch': 1, 'train': train, 'val': val, 'batch_size': 2}]
                original.best_epoch, original.best_score = 1, val['macro_f1']
                original.scheduler.step()
                original.checkpoint(1, False)
                original.checkpoint(1, True)
                best_bytes = (output / 'best.pt').read_bytes()
                (output / 'best.pt').write_bytes(b'interrupted later best')
                resumed = TransferTrainer(config, root, 'simple_cnn', 'phenotype', output, device='cpu')
                resumed.load_resume(output / 'resume.pt')
                self.assertEqual(resumed.start_epoch, 2)
                restored = torch.load(output / 'best.pt', weights_only=True)
                self.assertEqual(restored['epoch'], 1)
                for key, value in original.model.state_dict().items():
                    torch.testing.assert_close(resumed.model.state_dict()[key], value)
                self.assertTrue(resumed.optimizer.state_dict()['state'])
                result = resumed.fit()
                self.assertEqual(result['epochs'], 2)
                self.assertEqual(len(result['history']), 2)
                self.assertTrue((output / 'val_predictions.csv').is_file())
                evaluation = json.loads((output / 'evaluation.json').read_text())
                self.assertTrue(evaluation['checkpoint_reloaded'])


if __name__ == '__main__':
    unittest.main()
