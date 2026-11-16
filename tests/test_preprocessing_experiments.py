import copy
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from datasets.tongue_dataset import load_project_config
from datasets.transforms import preprocessing_digest
from scripts.run_preprocessing_experiments import ROOT, effective_config, main


class ExperimentConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.matrix = load_project_config(ROOT / 'configs/preprocessing_experiments.yaml')

    def test_baseline_retains_existing_preprocessing_fingerprint(self):
        for task, settings in self.matrix['tasks'].items():
            baseline = load_project_config(ROOT / settings['base_config'])
            config = effective_config(self.matrix, task, 'baseline', Path('isolated_run'))
            self.assertEqual(preprocessing_digest(config), preprocessing_digest(baseline))
            self.assertEqual(config['dataset']['split_manifest'], baseline['dataset']['split_manifest'])

    def test_experiments_do_not_mutate_base_or_matrix_and_keep_training_budget(self):
        original = copy.deepcopy(self.matrix)
        configs = [effective_config(self.matrix, 'segmentation', name, Path(name))
                   for name in ('baseline', 'denoising', 'clahe', 'denoising_clahe')]
        self.assertEqual(self.matrix, original)
        self.assertEqual(len({preprocessing_digest(config) for config in configs}), 4)
        self.assertEqual({config['runtime']['epochs'] for config in configs}, {10})
        self.assertEqual({config['runtime']['batch_size'] for config in configs}, {4})
        self.assertEqual({config['project']['seed'] for config in configs}, {42})

    def test_classification_instaboost_is_not_a_supported_experiment(self):
        with self.assertRaisesRegex(ValueError, 'segmentation-only'):
            effective_config(self.matrix, 'classification', 'instaboost', Path('invalid'))

    def test_excluded_last_variant_is_persisted_in_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'new_run'
            with patch('sys.argv', ['run_preprocessing_experiments', '--task', 'classification',
                                   '--variants', 'instaboost', '--output-dir', str(output)]):
                main()
            summary = json.loads((output / 'summary.json').read_text())
            self.assertEqual(len(summary['skipped']), 1)
            self.assertEqual(summary['skipped'][0]['variant'], 'instaboost')
            self.assertEqual(summary['runs'], [])

    def test_nested_effective_config_keeps_repository_root_for_prediction(self):
        from scripts import predict_masks
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            config = destination / 'nested' / 'run' / 'effective_config.yaml'
            config.parent.mkdir(parents=True)
            config.write_text('{}', encoding='utf-8')
            checkpoint = destination / 'model.pt'
            checkpoint.touch()
            args = SimpleNamespace(config=config, checkpoint=checkpoint, output_dir=destination,
                                   split='val', limit=1, image_path=None, device=None, threshold=None, save_json=None)
            report = dict(status='completed', prediction_mode='test', checkpoint_path=str(checkpoint),
                          device='cpu', num_images=0, output_dir=str(destination), predictions=[])
            with patch.object(predict_masks, 'parse_args', return_value=args), \
                 patch.object(predict_masks, 'build_prediction_records', return_value=[]) as records, \
                 patch.object(predict_masks, 'predict_records', return_value=report), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(predict_masks.main(), 0)
            self.assertEqual(records.call_args.kwargs['project_root'], ROOT)

    def test_nested_effective_config_keeps_repository_root_for_inference(self):
        from scripts import infer
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            config = destination / 'nested' / 'run' / 'effective_config.yaml'
            config.parent.mkdir(parents=True)
            config.write_text('{}', encoding='utf-8')
            checkpoint = destination / 'model.pt'
            checkpoint.touch()
            args = SimpleNamespace(config=config, checkpoint=checkpoint, output_dir=destination,
                                   input_image=destination / 'input.png')
            with patch.object(infer, 'parse_args', return_value=args), \
                 patch.object(infer, 'predict_single_image', return_value={}) as predict, \
                 patch.object(infer, 'ClassificationTrainer') as classifier, \
                 contextlib.redirect_stdout(io.StringIO()):
                classifier.return_value.dry_run_summary.return_value = {}
                self.assertEqual(infer.main(), 0)
            self.assertEqual(predict.call_args.kwargs['project_root'], ROOT)


if __name__ == '__main__':
    unittest.main()
