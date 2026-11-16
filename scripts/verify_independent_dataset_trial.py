"""Reproduce all source-pure trial checkpoints before authorizing their continuation."""
import argparse
import csv
import gc
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.independent_tongue import load_independent_config, prepare_independent_data
from datasets.mixed_tongue import TONGUEXPERT, SHEZHEN
from datasets.tonguexpert import file_digest
from evaluators.probability_metrics import probability_metrics
from trainers.independent_tongue import IndependentTrainer
from trainers.transfer_trainer import signature, atomic_json


def verify(config_path):
    config, mixed, baseline, policy = load_independent_config(config_path, ROOT)
    rows, metadata = prepare_independent_data(config, mixed, baseline, ROOT)
    output = ROOT / config['output_dir']
    checks = []
    for model in config['models']:
        initial_hash = None
        for source in config['sources']:
            directory = output / model / source
            report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
            if (report['status'] != 'completed' or report['epochs'] != 3 or report['batch_size'] != 8 or
                    report['image_size'] != [336, 336] or report['test_evaluated'] or not report['encoder_fully_unfrozen']):
                raise ValueError('Trial did not complete the registered memory workload')
            expected_ids = sorted(row['sample_id'] for row in rows if row['source_dataset'] == source and row['split'] == 'train')
            for entry in report['history']:
                train, val = entry['train'], entry['val']
                if (train['num_samples'] != 1284 or train['unique_images'] != 1284 or train['optimizer_steps'] != 161 or
                        train['exposure_sha256'] != signature(expected_ids) or val['num_samples'] != 143 or
                        {int(key): value for key, value in train['batch_sizes'].items()} != {8: 160, 4: 1}):
                    raise ValueError('Equal source exposure, batch8, or final partial batch was not preserved')
                if not math.isfinite(train['loss']) or not math.isfinite(val['loss']):
                    raise FloatingPointError('Nonfinite trial metric')
            if initial_hash is not None and report['source_initial_model_sha256'] != initial_hash:
                raise ValueError('Independent sources started with different initial states')
            initial_hash = report['source_initial_model_sha256']
            trainer = IndependentTrainer(config, mixed, baseline, policy, ROOT, model, source,
                                         output / 'independent_verification' / model / source)
            if (trainer.fingerprint != report['fingerprint'] or
                    trainer.metadata['source_initial_model_sha256'] != report['source_initial_model_sha256']):
                raise ValueError('Trial code/configuration no longer matches the checkpoint')
            resume = torch.load(directory / 'resume.pt', map_location='cpu', weights_only=True)
            projection_id = resume['optimizer_state']['param_groups'][1]['params'][0]
            if (resume['epoch'] != 3 or resume['scheduler_state']['last_epoch'] != 3 or
                    int(resume['optimizer_state']['state'][projection_id]['step']) != 483):
                raise ValueError('Actual trial optimizer or continuous scheduler state differs')
            best = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
            for state in (resume, best):
                if state['fingerprint'] != trainer.fingerprint:
                    raise ValueError('Trial checkpoint provenance mismatch')
                if any(not torch.equal(value, state['model_state'][key]) for key, value in trainer.inactive_initial.items()):
                    raise ValueError('Inactive source head changed')
            best_expected = max(entry['val']['macro_f1'] if source == TONGUEXPERT else -entry['val']['loss'] for entry in report['history'])
            if report['best_score'] != best_expected:
                raise ValueError('Source-native best checkpoint selection differs')
            trainer.model.load_state_dict(best['model_state'], strict=True)
            metrics, _ = trainer.run_epoch(False)
            if metrics['tasks'] != report['evaluation']['tasks'] or not math.isclose(metrics['loss'], report['evaluation']['loss'], rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError('Independent FP32 checkpoint inference did not reproduce validation')
            if source == TONGUEXPERT:
                with (directory / 'val_predictions.csv').open(encoding='utf-8') as handle:
                    predictions = list(csv.DictReader(handle))
                known = {(row['sample_id'], task): int(row[task]) for row in rows if row['source_dataset'] == source and row['split'] == 'val'
                         for task in baseline['tasks'] if int(row[task]) >= 0}
                if {(row['image_id'], row['task']): int(row['target']) for row in predictions} != known or len(predictions) != len(known):
                    raise ValueError('Sparse validation targets were omitted or imputed')
                for task, spec in baseline['tasks'].items():
                    subset = [row for row in predictions if row['task'] == task]
                    fresh = probability_metrics([int(row['target']) for row in subset],
                        [[float(row[f'probability_{i}']) for i in range(len(spec['classes']))] for row in subset], spec['classes'])
                    if fresh != metrics['tasks'][task]:
                        raise ValueError('CSV probabilities do not reproduce the trial metrics')
            elif metrics['tasks'] or metrics['macro_f1'] is not None:
                raise ValueError('Native-only source was incorrectly scored with TE labels')
            checks.append({'model': model, 'source': source, 'status': 'passed', 'fingerprint': trainer.fingerprint,
                           'report_sha256': file_digest(directory / 'report.json'), 'resume_sha256': file_digest(directory / 'resume.pt'),
                           'best_sha256': file_digest(directory / 'best.pt'), 'equal_exposures_verified': True,
                           'actual_optimizer_steps': 483, 'fresh_fp32_validation_reproduced': True,
                           'inactive_heads_unchanged': True, 'batch_size': 8, 'test_evaluated': False})
            del trainer, resume, best
            gc.collect()
            torch.cuda.empty_cache()
    result = {'status': 'passed', 'checks': checks, 'config_sha256': file_digest(config_path),
              'equal_data_metadata': metadata, 'test_evaluated': False}
    atomic_json(output / 'independent_verification.json', result)
    print(json.dumps({'status': 'passed', 'verified_runs': len(checks), 'test_evaluated': False}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/independent_trial336_v1.yaml')
    verify(parser.parse_args().config)
