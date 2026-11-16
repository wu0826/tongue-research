"""Additional fixed-checkpoint test exposure, separate from the sealed RSI session.

Lock all models before opening pixels. No training, BN recalibration, epoch/seed
selection or threshold fitting is performed. Re-entry verifies completed outputs.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix

from datasets.tonguexpert import file_digest
from datasets.tonguexpert_rsi import (RSIDataset, assert_disjoint, atomic_json, csv_rows,
    digest, image_hashes, load_config, read_json, source_records, write_csv)
from evaluators.tonguexpert_rsi import apply_candidate, compare
from scripts.verify_tonguexpert_rsi import audit_predictions, bootstrap
from trainers.tonguexpert_rsi import build_model
from trainers.transfer_trainer import seed_all


def now():
    return datetime.now(timezone.utc).isoformat()


def checked_inputs(config_path):
    settings = read_json(config_path)
    if (settings['seed'], settings['epoch'], settings['batch_size'], settings['precision']) != (42, 100, 8, 'fp32'):
        raise ValueError('Expected fixed seed42 epoch100 batch8 FP32 test')
    if settings['models'] != ['vit_b_16', 'resnet50', 'efficientnet_v2_s']:
        raise ValueError('Supplemental scope is exactly the remaining three models')
    config, baseline = load_config(ROOT / settings['source_config'], ROOT)
    old = ROOT / config['output_dir']
    protocol = read_json(old / 'protocol.json')
    snapshot = protocol['snapshot']
    if digest(snapshot) != protocol['protocol_sha'] or snapshot['config'] != config or snapshot['baseline'] != baseline:
        raise ValueError('Original frozen scientific protocol changed')
    selection = read_json(old / 'final_selection.json')
    if selection['test_used_for_selection'] or selection['seed'] != 42 or selection['epoch'] != 100:
        raise ValueError('Original selection is not eligible')
    if read_json(old / 'sealed_test_session.json')['status'] != 'completed':
        raise ValueError('Original test must already be sealed and completed')
    protected = dict(snapshot['implementation'])
    for name, sha in snapshot['imagenet'].items():
        protected[baseline['models'][name]] = sha
    for name in ['protocol.json', 'final_selection.json', 'search_selection.json', 'final_test.json',
                 'sealed_test_session.json', 'test_selected_pipeline_predictions.csv', 'RSI_REPORT.md']:
        path = old / name
        protected[path.relative_to(ROOT).as_posix()] = file_digest(path)
    protected[Path(config_path).resolve().relative_to(ROOT).as_posix()] = file_digest(config_path)
    protected['scripts/test_tonguexpert_supplemental.py'] = file_digest(ROOT / 'scripts/test_tonguexpert_supplemental.py')
    models = []
    for name in settings['models']:
        item = next(x for x in selection['confirmation'] if x['model'] == name)
        bases = [read_json(ROOT / p / 'report.json') for p in item['baseline_cases']]
        candidates = [read_json(ROOT / p / 'report.json') for p in item['candidate_cases']]
        decision = compare(candidates, bases, config['selection'], confirmation=True)
        if decision != item['decision'] or not decision['accepted'] or item['selected_cases'] != item['candidate_cases']:
            raise ValueError('Development selection changed')
        paths = [p for p in item['selected_cases'] if Path(p).name == 'seed42_fold0']
        if len(paths) != 1:
            raise ValueError('Seed42 checkpoint is ambiguous')
        directory = ROOT / paths[0]
        report, verification = read_json(directory / 'report.json'), read_json(directory / 'verification.json')
        effective = apply_candidate(config, item['selected_proposal'])
        effective['candidate_id'] = item['selected_proposal']['id']
        if (report['config'] != effective or report['seed'] != 42 or report['epochs'] != 100
                or report['model'] != name or report['status'] != 'completed'):
            raise ValueError('Selected report does not match the fixed development pipeline')
        if (verification['status'] != 'passed' or verification['checkpoint_sha'] != file_digest(directory / 'epoch100.pt')
                or verification['report_sha'] != file_digest(directory / 'report.json')):
            raise ValueError('Source case no longer matches its independent verification')
        for filename in ['report.json', 'epoch100.pt', 'verification.json']:
            protected[(directory / filename).relative_to(ROOT).as_posix()] = file_digest(directory / filename)
        models.append({'model': name, 'proposal': item['selected_proposal'], 'directory': paths[0],
                       'checkpoint_sha': verification['checkpoint_sha'], 'report_sha': verification['report_sha']})
    development, _ = source_records(config, baseline, ROOT)
    rows, _ = source_records(config, baseline, ROOT, test=True)
    assert_disjoint(development, rows)
    if len(rows) != 159 or Counter(t for row in rows for t in baseline['tasks'] if int(row[t]) >= 0) != Counter(
            {'coating_color': 37, 'body_color': 34, 'fissure': 58, 'toothmark': 64}):
        raise ValueError('Frozen test population changed')
    for directory in [ROOT / baseline['source']['manifest_dir'], ROOT / config['data_dir']]:
        for filename in directory.glob('*.csv'):
            protected[filename.relative_to(ROOT).as_posix()] = file_digest(filename)
    for path, expected in protected.items():
        if file_digest(ROOT / path) != expected:
            raise ValueError('Protected source changed: ' + path)
    frozen = {'settings': settings, 'protocol_sha': protocol['protocol_sha'], 'protected': protected,
              'models': models, 'test_rows_sha': digest(rows), 'tasks': baseline['tasks'],
              'test_images': 159, 'known_targets': 193, 'seed': 42, 'epoch': 100,
              'original_test_exposure_already_exists': True,
              'original_selected_model': selection['model'], 'original_target_reached': read_json(old / 'final_test.json')['target_reached']}
    return settings, config, baseline, rows, frozen


def independent_metrics(records, tasks):
    """Cross-library check from saved CSV, including probability-based OvR AUC."""
    result = {}
    for task, spec in tasks.items():
        selected = [r for r in records if r['task'] == task]
        y = np.array([int(r['target']) for r in selected])
        p = np.array([[float(r[f'probability_{i}']) for i in range(len(spec['classes']))] for r in selected])
        predicted = p.argmax(1)
        precision, recall, f1, _ = precision_recall_fscore_support(y, predicted,
            labels=list(range(len(spec['classes']))), average='macro', zero_division=0)
        result[task] = {'ACC': float(accuracy_score(y, predicted)), 'Precision': float(precision),
            'Recall': float(recall), 'F1-score': float(f1),
            'AUC': float(np.mean([roc_auc_score(y == i, p[:, i]) for i in range(len(spec['classes']))]))}
    return result, {k: float(np.mean([m[k] for m in result.values()])) for k in result[next(iter(result))]}


def verify_result(output, item, rows, baseline, frozen):
    name = item['model']
    report = read_json(output / f'{name}.json')
    path = output / f'{name}_predictions.csv'
    if report['frozen_sha'] != digest(frozen) or report['checkpoint_sha'] != item['checkpoint_sha'] or report['predictions_sha'] != file_digest(path):
        raise ValueError('Supplemental provenance changed')
    records = csv_rows(path)
    tasks, metrics = audit_predictions(records, rows, baseline['tasks'])
    independent, mean = independent_metrics(records, baseline['tasks'])
    if tasks != report['tasks'] or metrics != report['metrics']:
        raise ValueError('Saved CSV does not reproduce report')
    keys = {'ACC': 'accuracy', 'AUC': 'auc', 'Precision': 'precision', 'Recall': 'recall', 'F1-score': 'macro_f1'}
    for task in tasks:
        y = [int(r['target']) for r in records if r['task'] == task]
        pred = [max(range(len(baseline['tasks'][task]['classes'])), key=lambda i: float(r[f'probability_{i}'])) for r in records if r['task'] == task]
        if confusion_matrix(y, pred, labels=list(range(len(baseline['tasks'][task]['classes'])))).tolist() != tasks[task]['confusion_matrix']:
            raise ValueError('Independent confusion matrix mismatch')
        for key, original in keys.items():
            if not math.isclose(independent[task][key], tasks[task][original], abs_tol=1e-12):
                raise ValueError('Independent per-task metric mismatch')
    for key in keys:
        if not math.isclose(mean[key], metrics[key], abs_tol=1e-12):
            raise ValueError('Independent aggregate metric mismatch')
    if bootstrap(records, rows, baseline['tasks'], frozen['settings']['bootstrap_samples'],
                 frozen['settings']['bootstrap_seed']) != report['uncertainty']:
        raise ValueError('Bootstrap cannot be reproduced')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/tonguexpert_supplemental_test_v1.json')
    parser.add_argument('--mode', choices=['lock', 'run', 'verify'], required=True)
    args = parser.parse_args()
    settings, config, baseline, rows, frozen = checked_inputs(ROOT / args.config)
    output = ROOT / settings['output_dir']
    lock = output / 'protocol.json'
    if lock.exists():
        if read_json(lock)['frozen'] != frozen:
            raise ValueError('Supplemental lock cannot change after test exposure')
    elif args.mode == 'lock':
        atomic_json(lock, {'locked_at': now(), 'frozen_sha': digest(frozen), 'frozen': frozen,
            'authorization': 'User requested testing the remaining three models on 2026-11-16',
            'scope_change': 'Additional fixed-model test comparison after the original sealed test. No retrospective model reselection.'})
    else:
        raise ValueError('Lock the entire supplemental comparison before test inference')
    if args.mode == 'lock':
        print('Supplemental protocol locked; no test pixels opened.', flush=True)
        return
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = {}
    if args.mode == 'run':
        for row in rows:
            if image_hashes(ROOT / row['image_path']) != (row['sha256'], row['pixel_sha256']):
                raise ValueError('Held-out image changed')
        session = output / 'session.json'
        if not session.exists():
            atomic_json(session, {'status': 'started', 'started_at': now(), 'frozen_sha': digest(frozen),
                                  'no_post_test_tuning': True})
        for item in frozen['models']:
            name = item['model']
            if (output / f'{name}.json').exists():
                results[name] = verify_result(output, item, rows, baseline, frozen)
                continue
            started = time.perf_counter()
            seed_all(42)
            directory = ROOT / item['directory']
            checkpoint = torch.load(directory / 'epoch100.pt', map_location='cpu', weights_only=True)
            if checkpoint['epoch'] != 100:
                raise ValueError('Checkpoint is not terminal epoch100')
            effective = read_json(directory / 'report.json')['config']
            model = build_model(effective, baseline, name, ROOT).to(device)
            model.load_state_dict(checkpoint['model_state'], strict=True)
            model.eval()
            loader = torch.utils.data.DataLoader(RSIDataset(rows, baseline['tasks'], effective['preprocessing'], ROOT, False),
                                                  batch_size=8, shuffle=False, num_workers=0)
            records, seen = [], []
            with torch.inference_mode():
                for batch in loader:
                    predictions = model(batch['image'].to(device))
                    for column, task in enumerate(baseline['tasks']):
                        for index, sid in enumerate(batch['image_id']):
                            target = int(batch['targets'][index, column])
                            if target >= 0:
                                probabilities = predictions[task][index].float().softmax(-1).cpu().tolist()
                                records.append({'image_id': sid, 'task': task, 'target': target,
                                    **{f'probability_{i}': p for i, p in enumerate(probabilities)}})
                    seen.extend(batch['image_id'])
            if len(seen) != len(rows) or set(seen) != {r['sample_id'] for r in rows}:
                raise ValueError('Inference exposure mismatch')
            tasks, metrics = audit_predictions(records, rows, baseline['tasks'])
            path = output / f'{name}_predictions.csv'
            write_csv(path, records)
            report = {'status': 'completed', 'completed_at': now(), 'model': name, 'seed': 42, 'epoch': 100,
                'proposal': item['proposal']['id'], 'source_directory': item['directory'], 'frozen_sha': digest(frozen),
                'checkpoint_sha': item['checkpoint_sha'], 'predictions_sha': file_digest(path),
                'images': len(rows), 'known_targets': len(records), 'tasks': tasks, 'metrics': metrics,
                'precision': 'fp32', 'batch_size': 8, 'device': str(device), 'inference_seconds': time.perf_counter() - started,
                'uncertainty': bootstrap(records, rows, baseline['tasks'], settings['bootstrap_samples'], settings['bootstrap_seed']),
                'test_used_for_selection': False, 'training_executed': False,
                'scope': settings['scope'], 'limitations': 'Sparse manual labels, no fully labelled four-task test image, patient identity unavailable.'}
            atomic_json(output / f'{name}.json', report)
            results[name] = verify_result(output, item, rows, baseline, frozen)
            del model, checkpoint
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            print(name + ': test completed and independently recomputed.', flush=True)
    for item in frozen['models']:
        results[item['model']] = verify_result(output, item, rows, baseline, frozen)
    for path, sha in frozen['protected'].items():
        if file_digest(ROOT / path) != sha:
            raise ValueError('Protected original artifact changed: ' + path)
    verification = {'status': 'passed', 'verified_at': now(), 'frozen_sha': digest(frozen),
        'models': {name: {'metrics': r['metrics'], 'result_sha': file_digest(output / f'{name}.json'),
                          'predictions_sha': r['predictions_sha']} for name, r in results.items()},
        'checks': ['fixed checkpoints and reports', 'all 159 image identities and 193 known targets',
                   'saved CSV coverage and probability validity', 'independent sklearn five metrics and confusion matrices',
                   'reproducible group bootstrap', 'protected original artifacts unchanged'],
        'original_target_reached': frozen['original_target_reached'], 'no_retrospective_reselection': True}
    atomic_json(output / 'verification.json', verification)
    if args.mode == 'run':
        atomic_json(output / 'session.json', {**read_json(output / 'session.json'), 'status': 'completed', 'completed_at': now(),
            'result_sha': {name: file_digest(output / f'{name}.json') for name in results}})
    print('All supplemental test results verified.', flush=True)


if __name__ == '__main__':
    main()
