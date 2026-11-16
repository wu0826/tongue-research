"""Four-backbone source-specific comparison; formal training remains policy gated."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.mixed_tongue import load_mixed_config
from datasets.tonguexpert import file_digest
from trainers.mixed_tongue import require_training_enabled
from trainers.transfer_trainer import atomic_json
from scripts.run_transfer_comparison import run_with_oom_retry, MODEL_LABELS


def canonical_snapshot(config, baseline, policy):
    # YAML category IDs are integers; JSON object keys become strings on disk.
    return json.loads(json.dumps({'config': config, 'baseline': baseline, 'annotation_policy': policy}))


def aggregate(output, models, expected_epochs=None, experiment_kind=None):
    summaries, details, fixed_targets, manifest = [], [], None, None
    for model in models:
        directory = Path(output) / model
        report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
        evaluation = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8'))
        if report['status'] != 'completed' or report['stage'] != 'mixed_features' or report['model_name'] != model:
            raise ValueError('Expected completed mixed-source report')
        if expected_epochs is not None and report['epochs'] != expected_epochs:
            raise ValueError('Completed report has a different trial duration')
        if experiment_kind is not None and report.get('experiment_kind') != experiment_kind:
            raise ValueError('Cannot mix pilot and formal experiment reports')
        if report['test_evaluated'] or not evaluation['checkpoint_reloaded'] or evaluation['fingerprint'] != report['fingerprint']:
            raise ValueError('Invalid mixed-source evaluation provenance')
        if report['primary_metric_source'] != 'TonguExpertDatabase' or evaluation['metrics']['primary_metric_source'] != 'TonguExpertDatabase':
            raise ValueError('Cannot pool native annotation diagnostics with phenotype metrics')
        if file_digest(directory / 'best.pt') != report['checkpoint_sha256'] or evaluation['checkpoint_sha256'] != report['checkpoint_sha256']:
            raise ValueError('Mixed-source best checkpoint changed')
        if report['evaluation']['tasks'] != evaluation['metrics']['tasks']:
            raise ValueError('Reloaded evaluation differs from report')
        if [item['epoch'] for item in report['history']] != list(range(1, report['epochs'] + 1)):
            raise ValueError('Incomplete mixed-source history')
        if any(item['train']['num_samples'] != report['train_samples'] or item['val']['num_samples'] != report['val_samples'] for item in report['history']):
            raise ValueError('An epoch omitted mixed-source samples')
        if manifest is not None and manifest != report['data_manifest_sha256']:
            raise ValueError('Models used different frozen data')
        manifest = report['data_manifest_sha256']
        with (directory / 'val_predictions.csv').open(encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        targets = {(row['image_id'], row['task']): int(row['target']) for row in rows}
        if len(targets) != len(rows) or (fixed_targets is not None and targets != fixed_targets):
            raise ValueError('Validation targets differ across models')
        if len(rows) != sum(value['num_targets'] for value in evaluation['metrics']['tasks'].values()):
            raise ValueError('Validation prediction export is incomplete')
        if len({row['image_id'] for row in rows}) != report['source_counts']['TonguExpertDatabase/val']:
            raise ValueError('Some manually labelled TonguExpert validation images were omitted')
        fixed_targets = targets
        columns = {'ACC': 'accuracy', 'AUC': 'auc', 'Precision': 'precision', 'Recall': 'recall', 'F1-score': 'macro_f1'}
        task_metrics = evaluation['metrics']['tasks']
        for task, values in task_metrics.items():
            details.append({'model': MODEL_LABELS[model], 'source': 'TonguExpertDatabase', 'task': task,
                            **{column: values[key] for column, key in columns.items()}, 'known_val_labels': values['num_targets']})
        summaries.append({'model': MODEL_LABELS[model], 'source': 'TonguExpertDatabase',
                          'epochs': report['epochs'], 'best_epoch': report.get('best_epoch'),
                          **{column: sum(values[key] for values in task_metrics.values()) / len(task_metrics)
                             if all(values[key] is not None for values in task_metrics.values()) else None for column, key in columns.items()}})
    for filename, entries in [('feature_summary.csv', summaries), ('phenotype_metrics.csv', details)]:
        with (Path(output) / filename).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    result = {'status': 'completed', 'scope': 'mixed_features', 'manifest_sha256': manifest,
              'experiment_kind': experiment_kind, 'epochs_per_model': expected_epochs,
              'metric_source': 'TonguExpertDatabase', 'summary': summaries, 'test_evaluated': False,
              'native_metrics': 'positive-annotation loss only; no image-presence or complete-detection metric'}
    atomic_json(Path(output) / 'comparison.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/mixed_tongue_3000.yaml')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    config, baseline, policy = load_mixed_config(args.config, ROOT)
    require_training_enabled(config, policy)
    models = args.models or list(baseline['models'])
    if not models or any(name not in baseline['models'] for name in models):
        raise ValueError('Unknown mixed-source model')
    output = args.output_dir or ROOT / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    snapshot = canonical_snapshot(config, baseline, policy)
    snapshot_path = output / 'config_snapshot.json'
    if snapshot_path.exists() and json.loads(snapshot_path.read_text(encoding='utf-8')) != snapshot:
        raise ValueError('Output belongs to another trial configuration')
    atomic_json(snapshot_path, snapshot)
    kind, epochs = config.get('experiment_kind', 'research'), int(config['training']['epochs'])
    status = {'status': 'running', 'experiment_kind': kind, 'models': models, 'epochs_per_model': epochs,
              'completed_models': [], 'test_evaluated': False}
    atomic_json(output / 'run_status.json', status)
    try:
        for model in models:
            command = [sys.executable, '-B', str(ROOT / 'scripts/train_mixed_tongue.py'), '--config', str(args.config),
                       '--model', model, '--output-dir', str(output / model)]
            run_with_oom_retry(command, output / model, config['training']['batch_size'], config['training']['min_batch_size'])
            status['completed_models'].append(model)
            atomic_json(output / 'run_status.json', status)
        result = aggregate(output, models, epochs, kind)
    except Exception as error:
        atomic_json(output / 'run_status.json', {**status, 'status': 'failed', 'error': str(error)})
        raise
    atomic_json(output / 'run_status.json', {**status, 'status': 'completed'})
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
