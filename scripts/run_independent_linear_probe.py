"""Compare fixed-100 frozen penultimate encoders using the same TE task and new heads."""
import argparse
import csv
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.independent_tongue import prepare_independent_data
from datasets.mixed_tongue import MixedTongueDataset, mixed_collate, TONGUEXPERT
from datasets.tonguexpert import file_digest
from evaluators.linear_probe import feature_scaler, fit_probe, predict_probe
from evaluators.probability_metrics import probability_metrics
from models.independent_tongue import build_independent_model
from trainers.independent_formal import load_formal_config
from trainers.source_comparison import model_digest
from trainers.transfer_trainer import atomic_json, seed_all

METRICS = {'ACC': 'accuracy', 'AUC': 'auc', 'Precision': 'precision', 'Recall': 'recall', 'F1-score': 'macro_f1'}


def protocol(path):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if (config['scope'] != 'independent_frozen_linear_probe' or config['evaluation_enabled'] is not True or
            config['encoder_training_enabled'] is not False or config['source_checkpoint'] != 'epoch100' or
            config['head_epochs'] != 20 or config['batch_size'] != 8 or
            config['validation_selection'] != 'none_fixed_terminal_epoch' or
            config['feature_layer'] != 'encoder_penultimate_before_projection'):
        raise ValueError('Unexpected or unfrozen common-task evaluation protocol')
    output = ROOT / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    content = {'config': config, 'config_sha256': file_digest(path),
               'implementation_sha256': {name: file_digest(ROOT / name) for name in
                   ('evaluators/linear_probe.py', 'scripts/run_independent_linear_probe.py')}}
    snapshot_path = output / 'protocol_snapshot.json'
    if snapshot_path.exists():
        prior = json.loads(snapshot_path.read_text(encoding='utf-8'))
        if any(prior[key] != value for key, value in content.items()):
            raise ValueError('Probe output belongs to a different prespecified evaluation protocol')
    else:
        atomic_json(snapshot_path, {**content, 'prespecified_at_utc': datetime.now(timezone.utc).isoformat()})
    return config, output


def extract_features(config, formal, mixed, baseline, policy, rows, model_name, source, validation_only=False):
    formal_output = ROOT / formal['output_dir']
    pair = json.loads((formal_output / model_name / 'pair_result.json').read_text(encoding='utf-8'))
    directory = ROOT / pair['groups'][source]
    report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
    checkpoint = directory / (config['source_checkpoint'] + '.pt')
    digest = file_digest(checkpoint)
    if digest != report['snapshots']['epoch100']['checkpoint_sha256']:
        raise ValueError('Fixed-100 source checkpoint changed')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    seed_all(config['seed'])
    model = build_independent_model(formal, mixed, baseline, policy, model_name, ROOT)
    model.load_state_dict(state['model_state'], strict=True)
    before = model_digest(model.state_dict())
    del state
    gc.collect()
    model.requires_grad_(False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    projection = model.backbone.projection
    model.backbone.projection = nn.Identity()
    cache = {}
    try:
        for split in (('val',) if validation_only else ('train', 'val')):
            selected = [row for row in rows if row['source_dataset'] == TONGUEXPERT and row['split'] == split]
            dataset = MixedTongueDataset(selected, list(baseline['tasks']), mixed['preprocessing'], ROOT,
                policy['native_classes'], policy['ignored_native_ids'], mixed['adapter']['num_queries'], training=False)
            loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=mixed_collate)
            features, targets, identifiers = [], [], []
            with torch.no_grad():
                for batch in loader:
                    values = model.backbone.forward_features(batch['image'].to(device)).float().cpu()
                    if not torch.isfinite(values).all():
                        raise FloatingPointError('Nonfinite frozen penultimate feature')
                    features.append(values)
                    targets.append(batch['targets'].cpu())
                    identifiers.extend(batch['image_id'])
            cache[split] = {'features': torch.cat(features), 'targets': torch.cat(targets), 'identifiers': identifiers}
    finally:
        model.backbone.projection = projection
    if model_digest(model.state_dict()) != before:
        raise ValueError('Frozen encoder parameters or normalization buffers changed')
    del model, projection
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    cache.update(source_checkpoint_sha256=digest, encoder_state_sha256=before,
                 encoder_unchanged=True, feature_precision='fp32', feature_layer=config['feature_layer'])
    return cache


def run(path, verify_only=False, prepare_only=False):
    torch.set_num_threads(1)
    config, output = protocol(path)
    if prepare_only:
        print(json.dumps({'status': 'protocol_prespecified', 'output': str(output)}))
        return
    formal, mixed, baseline, policy, _, _ = load_formal_config(ROOT / config['formal_config'], ROOT)
    formal_output = ROOT / formal['output_dir']
    source_audit = json.loads((formal_output / 'independent_verification.json').read_text(encoding='utf-8'))
    if source_audit['status'] != 'passed' or len(source_audit['checks']) != 8 or len(source_audit['scores']) != 32:
        raise ValueError('All formal sources must pass independent validation before common evaluation')
    rows, data_metadata = prepare_independent_data(formal, mixed, baseline, ROOT)
    results, checks = [], []
    initial_heads = {}
    for model in formal['models']:
        for source in formal['sources']:
            directory = output / model / source
            directory.mkdir(parents=True, exist_ok=True)
            result_path = directory / 'result.json'
            if verify_only:
                result = json.loads(result_path.read_text(encoding='utf-8'))
                if (file_digest(directory / 'features.pt') != result['features_sha256'] or
                        file_digest(directory / 'probe.pt') != result['probe_sha256']):
                    raise ValueError('Frozen features or fitted common head changed')
                cache = torch.load(directory / 'features.pt', map_location='cpu', weights_only=True)
                fresh = extract_features(config, formal, mixed, baseline, policy, rows, model, source, validation_only=True)
                if fresh['source_checkpoint_sha256'] != cache['source_checkpoint_sha256'] or fresh['val']['identifiers'] != cache['val']['identifiers']:
                    raise ValueError('Frozen evaluation provenance differs')
                torch.testing.assert_close(fresh['val']['features'], cache['val']['features'], rtol=1e-5, atol=1e-6)
                state = torch.load(directory / 'probe.pt', map_location='cpu', weights_only=True)
                mean, scale = feature_scaler(cache['train']['features'], config['constant_feature_epsilon'])
                torch.testing.assert_close(mean, state['feature_mean'], rtol=0, atol=0)
                torch.testing.assert_close(scale, state['feature_scale'], rtol=0, atol=0)
                metrics, records = predict_probe(state, fresh['val']['features'], fresh['val']['targets'], fresh['val']['identifiers'], baseline['tasks'])
                if metrics['tasks'] != result['metrics']['tasks']:
                    raise ValueError('Fresh encoder and reloaded head do not reproduce common-task metrics')
                if state['optimizer_steps'] != 3220 or state['scheduler_last_epoch'] != 20:
                    raise ValueError('Common probe update budget differs')
                with (directory / 'val_predictions.csv').open(encoding='utf-8') as handle:
                    predictions = list(csv.DictReader(handle))
                known = {(row['sample_id'], task): int(row[task]) for row in rows if row['source_dataset'] == TONGUEXPERT and row['split'] == 'val'
                         for task in baseline['tasks'] if int(row[task]) >= 0}
                if len(predictions) != len(known) or {(row['image_id'], row['task']): int(row['target']) for row in predictions} != known:
                    raise ValueError('Common evaluation omitted known targets')
                for task, spec in baseline['tasks'].items():
                    subset = [row for row in predictions if row['task'] == task]
                    values = probability_metrics([int(row['target']) for row in subset],
                        [[float(row[f'probability_{i}']) for i in range(len(spec['classes']))] for row in subset], spec['classes'])
                    if values != metrics['tasks'][task]:
                        raise ValueError('Common-task probability metrics do not reproduce')
                checks.append({'model': model, 'source': source, 'status': 'passed', 'encoder_frozen': True,
                               'fresh_val_features_and_head_reproduced': True, 'known_val_targets': len(known), 'test_evaluated': False})
                del cache, fresh, state
            elif result_path.exists():
                result = json.loads(result_path.read_text(encoding='utf-8'))
            else:
                cache = extract_features(config, formal, mixed, baseline, policy, rows, model, source)
                if len(cache['train']['features']) != 1284 or len(cache['val']['features']) != 143:
                    raise ValueError('Common task data counts differ')
                torch.save(cache, directory / 'features.pt')
                state, _ = fit_probe(cache['train']['features'], cache['train']['targets'], baseline['tasks'], config)
                metrics, records = predict_probe(state, cache['val']['features'], cache['val']['targets'], cache['val']['identifiers'], baseline['tasks'])
                torch.save(state, directory / 'probe.pt')
                fields = ['image_id', 'task', 'target'] + [f'probability_{i}' for i in range(max(len(t['classes']) for t in baseline['tasks'].values()))]
                with (directory / 'val_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(records)
                result = {'model': model, 'source': source, 'metrics': metrics, 'encoder_frozen': True,
                    'feature_dim': state['feature_dim'], 'initial_head_sha256': state['initial_head_sha256'],
                    'source_checkpoint_sha256': cache['source_checkpoint_sha256'], 'features_sha256': file_digest(directory / 'features.pt'),
                    'probe_sha256': file_digest(directory / 'probe.pt'), 'common_train_manifest_sha256': data_metadata['manifest_sha256'][TONGUEXPERT],
                    'encoder_training_sources_mixed': False, 'additional_target_label_training_for_new_head': True, 'test_evaluated': False}
                atomic_json(result_path, result)
                del cache, state
                print(json.dumps({'model': model, 'source': source, 'common_probe': 'completed'}), flush=True)
            if model in initial_heads and initial_heads[model] != result['initial_head_sha256']:
                raise ValueError('Common source heads were not initialized identically')
            initial_heads[model] = result['initial_head_sha256']
            results.append(result)
            gc.collect()
    if verify_only:
        atomic_json(output / 'independent_verification.json', {'status': 'passed', 'checks': checks, 'test_evaluated': False})
    else:
        atomic_json(output / 'results.json', {'status': 'completed', 'results': results, 'test_evaluated': False})
        scores = [{'model': row['model'], 'source': row['source'],
                   **{label: sum(task[key] for task in row['metrics']['tasks'].values()) / len(row['metrics']['tasks'])
                      if all(task[key] is not None for task in row['metrics']['tasks'].values()) else None for label, key in METRICS.items()}}
                  for row in results]
        with (output / 'metrics.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
            writer.writeheader()
            writer.writerows(scores)
    print(json.dumps({'status': 'passed' if verify_only else 'completed', 'runs': len(results), 'test_evaluated': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/independent_linear_probe_v1.yaml')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    run(args.config, args.verify_only, args.prepare_only)
