"""Verify completed mixed-source runs, saved predictions, and fresh-process FP32 inference."""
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
from datasets.mixed_tongue import load_mixed_config, load_mixed_registry, TONGUEXPERT, SHEZHEN
from datasets.tonguexpert import file_digest
from evaluators.probability_metrics import probability_metrics
from trainers.mixed_tongue import MixedTrainer
from trainers.transfer_trainer import atomic_json
from scripts.run_mixed_tongue_comparison import aggregate, canonical_snapshot


def verify(config_path, output=None):
    config, baseline, policy = load_mixed_config(config_path, ROOT)
    output = Path(output or ROOT / config['output_dir'])
    snapshot = json.loads((output / 'config_snapshot.json').read_text(encoding='utf-8'))
    if snapshot != canonical_snapshot(config, baseline, policy):
        raise ValueError('Completed run configuration snapshot changed')
    rows, metadata = load_mixed_registry(config, baseline, ROOT)
    known = {(row['sample_id'], task): int(row[task]) for row in rows
             if row['source_dataset'] == TONGUEXPERT and row['split'] == 'val'
             for task in baseline['tasks'] if int(row[task]) >= 0}
    models = list(baseline['models'])
    comparison = aggregate(output, models, config['training']['epochs'], config.get('experiment_kind', 'research'))
    checks = []
    for model in models:
        directory = output / model
        report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
        if report['data_manifest_sha256'] != metadata['manifest_sha256']:
            raise ValueError('Completed model used another frozen dataset')
        if report['initialization'] != 'fresh_imagenet_with_new_source_specific_heads':
            raise ValueError('Unexpected training initialization')
        if report['epochs'] != config['training']['epochs']:
            raise ValueError('Trial duration does not match configuration')
        for entry in report['history']:
            for split in ('train', 'val'):
                result = entry[split]
                expected_total = sum(row['split'] == split for row in rows)
                expected_native = sum(row['split'] == split and row['source_dataset'] == SHEZHEN for row in rows)
                if result['num_samples'] != expected_total or result['native_auxiliary']['images'] != expected_native:
                    raise ValueError('Some training or validation source samples were omitted')
                if not math.isfinite(result['loss']) or not math.isfinite(result['native_auxiliary']['mean_positive_set_loss']):
                    raise FloatingPointError('Non-finite loss in completed history')
        with (directory / 'val_predictions.csv').open(encoding='utf-8') as handle:
            predictions = list(csv.DictReader(handle))
        saved_targets = {(row['image_id'], row['task']): int(row['target']) for row in predictions}
        if len(saved_targets) != len(predictions) or saved_targets != known:
            raise ValueError('Saved predictions differ from every known frozen validation target')
        for task, spec in baseline['tasks'].items():
            subset = [row for row in predictions if row['task'] == task]
            values = probability_metrics([int(row['target']) for row in subset],
                [[float(row[f'probability_{index}']) for index in range(len(spec['classes']))] for row in subset], spec['classes'])
            if values != report['evaluation']['tasks'][task]:
                raise ValueError('Saved probabilities do not reproduce reported metrics')
        checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
        if checkpoint['fingerprint'] != report['fingerprint'] or checkpoint['epoch'] != report['best_epoch']:
            raise ValueError('Wrong best checkpoint')
        trainer = MixedTrainer(config, baseline, policy, ROOT, model, output / 'independent_verification' / model,
                               batch_size=report['batch_size'])
        if trainer.fingerprint != report['fingerprint']:
            raise ValueError('Fresh evaluator fingerprint does not match the completed trial')
        trainer.model.load_state_dict(checkpoint['model_state'], strict=True)
        metrics, fresh_predictions = trainer.run_epoch(False, export_predictions=True)
        if metrics['tasks'] != report['evaluation']['tasks']:
            raise ValueError('Fresh-process checkpoint inference does not reproduce metrics')
        if len(fresh_predictions) != len(known):
            raise ValueError('Fresh evaluator omitted known labels')
        native_loss = report['evaluation']['native_auxiliary']['mean_positive_set_loss']
        if not math.isclose(metrics['native_auxiliary']['mean_positive_set_loss'], native_loss, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError('Fresh native positive loss differs from saved evaluation')
        attempts = json.loads((directory / 'attempts.json').read_text(encoding='utf-8'))
        if not attempts or attempts[-1]['exit_code'] != 0 or any(attempt['exit_code'] not in (0, 42) for attempt in attempts):
            raise ValueError('Completed trial includes unexplained worker failures')
        checks.append({'model': model, 'status': 'passed', 'epochs': report['epochs'],
                       'all_epoch_samples_verified': True, 'known_val_targets': len(known),
                       'prediction_metrics_recomputed': True, 'fresh_checkpoint_inference_reproduced': True,
                       'native_loss_reproduced': True, 'batch_size': report['batch_size'],
                       'precision': report['precision_training'], 'cuda_oom_retries': sum(item['exit_code'] == 42 for item in attempts),
                       'checkpoint_sha256': file_digest(directory / 'best.pt')})
        del trainer, checkpoint
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = {'status': 'passed', 'experiment_kind': config.get('experiment_kind', 'research'), 'models': checks,
              'data_manifest_sha256': metadata['manifest_sha256'], 'split_counts': metadata['split_counts'],
              'test_evaluated': False, 'metrics_scope': comparison['metric_source']}
    atomic_json(output / 'independent_verification.json', result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/mixed_tongue_pilot20.yaml')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    verify(args.config, args.output_dir)
