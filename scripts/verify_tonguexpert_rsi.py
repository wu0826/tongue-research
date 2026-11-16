"""Fresh checkpoint inference, probability audits, and one locked held-out test session."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from datasets.tonguexpert import file_digest
from datasets.tonguexpert_rsi import (atomic_json, csv_rows, digest, image_hashes, load_config, read_json,
                                     RSIDataset, source_records, write_csv)
from evaluators.tonguexpert_rsi import apply_candidate, choose_search, compare, metrics_from_predictions
from trainers.source_comparison import model_digest
from trainers.tonguexpert_rsi import RSITrainer, build_model
from trainers.transfer_trainer import seed_all


def audit_predictions(records, rows, tasks):
    expected = {(r['sample_id'], task, int(r[task])) for r in rows for task in tasks if int(r[task]) >= 0}
    actual = [(r['image_id'], r['task'], int(r['target'])) for r in records]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('Prediction coverage/targets differ from the frozen manual labels')
    return metrics_from_predictions(records, tasks)


def compare_probabilities(actual, saved, tasks):
    key = lambda r: (r['image_id'], r['task'])
    a, b = sorted(actual, key=key), sorted(saved, key=key)
    if len(a) != len(b):
        raise ValueError('Different prediction counts')
    maximum = 0.
    for x, y in zip(a, b):
        if key(x) != key(y) or int(x['target']) != int(y['target']):
            raise ValueError('Prediction identity or manual target mismatch')
        for i in range(len(tasks[x['task']]['classes'])):
            difference = abs(float(x[f'probability_{i}']) - float(y[f'probability_{i}']))
            maximum = max(maximum, difference)
    if maximum > 1e-5:
        raise ValueError('Fresh FP32 probabilities differ by more than 1e-5')
    return maximum


def verify_case(config, baseline, directory):
    from scripts.run_tonguexpert_rsi import freeze, case_rows
    protocol, rows, folds = freeze(config, baseline)
    directory = Path(directory)
    report = read_json(directory / 'report.json')
    proposal = read_json(directory / 'proposal.json')
    expected_config = apply_candidate(config, proposal)
    expected_config['candidate_id'] = proposal['id']
    batch = report['config']['training']['batch_size']
    if batch not in (8, 4, 2, 1):
        raise ValueError('Unregistered physical batch')
    expected_config['training']['batch_size'] = batch
    if expected_config != report['config']:
        raise ValueError('Case differs from its reviewed, prespecified candidate')
    fold = int(report['case'].removeprefix('inner_fold')) if report['case'].startswith('inner_fold') else 0
    role = 'inner' if report['case'].startswith('inner_fold') else 'confirmation'
    train, val, case = case_rows(rows, folds, role, fold)
    trainer = RSITrainer(report['config'], baseline, ROOT, train, val, report['model'], report['seed'], directory,
                         protocol['protocol_sha'], case)
    state = torch.load(directory / 'epoch100.pt', map_location='cpu', weights_only=True)
    resume = torch.load(directory / 'resume.pt', map_location='cpu', weights_only=True)
    if state['fingerprint'] != trainer.fingerprint or resume['fingerprint'] != trainer.fingerprint:
        raise ValueError('Checkpoint fingerprint mismatch')
    if state['epoch'] != 100 or report['epochs'] != 100 or len(report['history']) != 100:
        raise ValueError('Incomplete trajectory')
    expected_steps = math.ceil(len(train) / report['config']['training']['batch_size'])
    initial_lr = [report['config']['training']['backbone_lr'], report['config']['training']['head_lr']]
    for epoch, item in enumerate(report['history'], 1):
        if item['epoch'] != epoch or item['train']['optimizer_steps'] != expected_steps:
            raise ValueError('Missing/duplicated optimizer updates')
        for key, selected in [('train', train), ('val', val)]:
            value = item[key]
            if value['num_samples'] != len(selected) or value['unique_images'] != len(selected):
                raise ValueError('Sample omission or duplication')
            if value['exposure_sha256'] != digest(sorted(r['sample_id'] for r in selected)):
                raise ValueError('Unexpected source exposure')
            if not math.isfinite(value['loss']):
                raise ValueError('Non-finite history')
        minimum = report['config']['training']['cosine_min_ratio']
        factor = minimum + (1 - minimum) * .5 * (1 + math.cos(math.pi * (epoch - 1) / 100))
        if any(not math.isclose(actual, expected * factor, rel_tol=1e-10, abs_tol=1e-12)
               for actual, expected in zip(item['learning_rates'], initial_lr)):
            raise ValueError('Scheduler reset or drift')
    actual_steps = max(int(v['step']) for v in resume['optimizer_state']['state'].values() if 'step' in v)
    if actual_steps != expected_steps * 100 or resume['steps'] != actual_steps or report['steps'] != actual_steps:
        raise ValueError('AdamW state does not support declared step count')
    if resume['scheduler_state']['last_epoch'] != 100:
        raise ValueError('Scheduler did not complete fixed horizon')
    if report['train_counts'] != trainer.counts or report['pairing'] != trainer.pairing:
        raise ValueError('Initial state or train-only class weights mismatch')
    if report['config']['training']['ema_decay'] and resume['ema_updates'] != actual_steps:
        raise ValueError('EMA counter mismatch')
    if model_digest(state['model_state']) == trainer.initial_sha:
        raise ValueError('Final model did not change')
    trainer.current_epoch = 100
    trainer.model.load_state_dict(state['model_state'], strict=True)
    fresh, predictions = trainer.epoch(False, export=True)
    saved = csv_rows(directory / 'predictions.csv')
    tasks, metrics = audit_predictions(saved, val, baseline['tasks'])
    maximum = compare_probabilities(predictions, saved, baseline['tasks'])
    if metrics != report['metrics'] or tasks != report['tasks'] or fresh['metrics'] != report['metrics']:
        raise ValueError('Metrics do not reproduce')
    best = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
    if best['epoch'] != report['best_epoch']:
        raise ValueError('Best-window snapshot mismatch')
    trainer.model.load_state_dict(best['model_state'], strict=True)
    _, best_predictions = trainer.epoch(False, export=True)
    compare_probabilities(best_predictions, csv_rows(directory / 'best_predictions.csv'), baseline['tasks'])
    _, best_metrics = audit_predictions(csv_rows(directory / 'best_predictions.csv'), val, baseline['tasks'])
    if best_metrics != report['best_metrics']:
        raise ValueError('Exploratory best does not reproduce')
    verified = {'status': 'passed', 'verified_at': datetime.now(timezone.utc).isoformat(),
                'report_sha': file_digest(directory / 'report.json'), 'checkpoint_sha': file_digest(directory / 'epoch100.pt'),
                'protocol_sha': protocol['protocol_sha'], 'fresh_FP32_inference': True,
                'known_val_targets': len(saved), 'max_probability_error': maximum,
                'actual_AdamW_steps': actual_steps, 'train_only_weights_verified': True,
                'terminal_and_best_checkpoints_verified': True, 'test_evaluated': False}
    atomic_json(directory / 'verification.json', verified)
    print(str(directory.relative_to(ROOT)) + ': independently verified', flush=True)


def bootstrap(records, rows, tasks, samples, seed):
    """Paired tasks share the same group resampling weights; unknowns stay excluded."""
    groups = sorted({r['group_id'] for r in rows})
    mapping = {r['sample_id']: groups.index(r['group_id']) for r in rows}
    rng, estimates, skipped = np.random.RandomState(seed), [], 0
    arrays = {}
    for task, spec in tasks.items():
        selected = [r for r in records if r['task'] == task]
        truth = np.array([int(r['target']) for r in selected])
        prediction = np.array([max(range(len(spec['classes'])), key=lambda i: float(r[f'probability_{i}'])) for r in selected])
        arrays[task] = (truth, prediction, np.array([mapping[r['image_id']] for r in selected]), len(spec['classes']))
    for _ in range(samples):
        multiplicities = np.bincount(rng.randint(len(groups), size=len(groups)), minlength=len(groups))
        accuracies, f1s = [], []
        for truth, prediction, group, count in arrays.values():
            weight = multiplicities[group]
            if weight.sum() == 0:
                break
            matrix = np.zeros((count, count))
            np.add.at(matrix, (truth, prediction), weight)
            accuracies.append(float(np.trace(matrix) / matrix.sum()))
            denominator = matrix.sum(0) + matrix.sum(1)
            f1s.append(float(np.divide(2 * matrix.diagonal(), denominator,
                                      out=np.zeros(count), where=denominator > 0).mean()))
        if len(accuracies) != len(tasks):
            skipped += 1
            continue
        estimates.append([np.mean(accuracies), np.mean(f1s)])
    if not estimates:
        raise ValueError('No valid bootstrap samples')
    interval = np.percentile(np.asarray(estimates), [2.5, 97.5], axis=0)
    return {'method': 'percentile_bootstrap_known_image_groups', 'seed': seed, 'draws': samples,
            'valid_draws': len(estimates), 'skipped_missing_entire_task': skipped,
            'ACC_95pct': interval[:, 0].tolist(), 'F1_95pct': interval[:, 1].tolist(),
            'scope': 'test-sampling uncertainty for one fixed seed42 model, not training-seed variability'}


def final_test(config, baseline):
    from scripts.run_tonguexpert_rsi import freeze
    protocol, _, _ = freeze(config, baseline, verify_images=True)
    output = ROOT / config['output_dir']
    selection_path = output / 'final_selection.json'
    selection = read_json(selection_path)
    if selection['test_used_for_selection'] or selection['seed'] != 42 or selection['epoch'] != 100:
        raise ValueError('Unacceptable final model selection')
    search = read_json(output / 'search_selection.json')
    if choose_search(search['results']) != search['proposal']:
        raise ValueError('Inner candidate choice does not follow prespecified acceptance')
    selected_models = []
    for model in selection['confirmation']:
        base_reports = [read_json(ROOT / d / 'report.json') for d in model['baseline_cases']]
        changed_reports = [read_json(ROOT / d / 'report.json') for d in model['candidate_cases']]
        if [r['seed'] for r in base_reports] != config['confirmation_seeds']:
            raise ValueError('Confirmation omitted or selected seeds')
        decision = compare(changed_reports, base_reports, config['selection'], confirmation=True)
        use_candidate = search['proposal']['id'] != 'baseline' and decision['accepted']
        expected_cases = model['candidate_cases'] if use_candidate else model['baseline_cases']
        expected_id = search['proposal']['id'] if use_candidate else 'baseline'
        if (decision != model['decision'] or model['selected_cases'] != expected_cases
                or model['selected_proposal']['id'] != expected_id):
            raise ValueError('Confirmation selection does not follow prespecified safeguards')
        values = changed_reports if use_candidate else base_reports
        means = [sum(r['metrics'][key] for r in values) / len(values) for key in ('ACC', 'F1-score')]
        # statistics.mean uses exact ratios; allow only final float-rounding differences.
        if not math.isclose(means[0], model['mean_ACC'], abs_tol=1e-12) or not math.isclose(means[1], model['mean_F1'], abs_tol=1e-12):
            raise ValueError('Declared confirmation mean mismatch')
        selected_models.append(model)
        for directory in set(model['baseline_cases'] + model['candidate_cases']):
            path = ROOT / directory
            verification = read_json(path / 'verification.json')
            if (verification['status'] != 'passed' or verification['report_sha'] != file_digest(path / 'report.json')
                    or verification['checkpoint_sha'] != file_digest(path / 'epoch100.pt')):
                raise ValueError('Confirmation not independently verified')
    if {r['model'] for r in selected_models} != set(config['models']) or len(selected_models) != len(config['models']):
        raise ValueError('Final selection did not include all four model comparisons')
    winner = sorted(selected_models, key=lambda r: (-r['mean_ACC'], -r['mean_F1'], r['model']))[0]
    if winner['model'] != selection['model'] or winner['selected_proposal'] != selection['proposal']:
        raise ValueError('Final model was not selected by the locked development rule')
    for label, paths in [('selected_pipeline', winner['selected_cases']), ('same_model_baseline', winner['baseline_cases'])]:
        expected = next(path for path in paths if Path(path).name.startswith('seed42_'))
        if selection['checkpoints'][label]['directory'] != expected:
            raise ValueError('Final checkpoint is not the fixed seed42 trajectory')
    session_path = output / 'sealed_test_session.json'
    frozen = {'selection_sha': file_digest(selection_path), 'protocol_sha': protocol['protocol_sha'],
              'checkpoints': selection['checkpoints']}
    for item in selection['checkpoints'].values():
        path = ROOT / item['directory']
        if file_digest(path / 'epoch100.pt') != item['checkpoint_sha'] or file_digest(path / 'report.json') != item['report_sha']:
            raise ValueError('Selected checkpoint or report changed before final test')
    if session_path.exists():
        session = read_json(session_path)
        if session['frozen'] != frozen:
            raise ValueError('Cannot reopen test for another model or protocol')
        if session['status'] == 'completed':
            if not (output / 'final_test.json').exists():
                raise ValueError('Completed test session lacks its report')
            return read_json(output / 'final_test.json')
    else:
        atomic_json(session_path, {'status': 'started', 'started_at': datetime.now(timezone.utc).isoformat(),
                                  'frozen': frozen, 'no_post_test_tuning': True})
    # First and only training-pipeline entry point that opens held-out test images.
    rows, _ = source_records(config, baseline, ROOT, test=True)
    if len(rows) != config['expected_counts']['test']:
        raise ValueError('Unexpected labelled test count')
    for row in rows:
        if image_hashes(ROOT / row['image_path']) != (row['sha256'], row['pixel_sha256']):
            raise ValueError('Held-out image changed')
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    values, cache = {}, {}
    for label, item in selection['checkpoints'].items():
        if item['checkpoint_sha'] in cache:
            values[label] = {**cache[item['checkpoint_sha']], 'same_checkpoint_as_selected': True}
            continue
        directory = ROOT / item['directory']
        report = read_json(directory / 'report.json')
        checkpoint = torch.load(directory / 'epoch100.pt', map_location='cpu', weights_only=True)
        seed_all(42)
        model = build_model(report['config'], baseline, report['model'], ROOT).to(device)
        model.load_state_dict(checkpoint['model_state'], strict=True)
        model.eval()
        dataset = RSIDataset(rows, baseline['tasks'], report['config']['preprocessing'], ROOT, False)
        loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
        records, seen = [], []
        with torch.no_grad():
            for batch in loader:
                predictions = model(batch['image'].to(device))
                for column, task in enumerate(baseline['tasks']):
                    for index, sid in enumerate(batch['image_id']):
                        target = int(batch['targets'][index, column])
                        if target < 0:
                            continue
                        p = predictions[task][index].float().softmax(-1).cpu().tolist()
                        records.append({'image_id': sid, 'task': task, 'target': target,
                                        **{f'probability_{i}': value for i, value in enumerate(p)}})
                seen.extend(batch['image_id'])
        if len(seen) != len(rows) or set(seen) != {r['sample_id'] for r in rows}:
            raise ValueError('Test image exposure mismatch')
        task_metrics, metrics = audit_predictions(records, rows, baseline['tasks'])
        path = output / f'test_{label}_predictions.csv'
        write_csv(path, records)
        # Recompute from the saved file, independently of the in-memory scores.
        saved_tasks, saved_metrics = audit_predictions(csv_rows(path), rows, baseline['tasks'])
        if saved_tasks != task_metrics or saved_metrics != metrics:
            raise ValueError('Final test CSV does not reproduce')
        value = {'metrics': metrics, 'tasks': task_metrics, 'images': len(rows), 'known_targets': len(records),
                 'checkpoint_sha': item['checkpoint_sha'], 'predictions_sha': file_digest(path),
                 'uncertainty': bootstrap(records, rows, baseline['tasks'], config['test']['bootstrap_samples'],
                                          config['test']['bootstrap_seed'])}
        values[label] = value
        cache[item['checkpoint_sha']] = value
        del model, checkpoint
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    reached = values['selected_pipeline']['metrics']['ACC'] >= config['test']['target_accuracy']
    result = {'status': 'completed', 'completed_at': datetime.now(timezone.utc).isoformat(), 'frozen': frozen,
              'selection': selection, 'results': values, 'test_evaluated': True, 'target_reached': reached,
              'target_definition': 'fixed selected pipeline, seed42 epoch100, four-task mean known-label ACC >= 0.90',
              'academic_integrity': 'No test-based reselection, exclusions, relabeling, threshold tuning or seed picking',
              'limitation': 'point estimate only; unknown targets excluded; patient_id unavailable'}
    atomic_json(output / 'final_test.json', result)
    atomic_json(session_path, {**read_json(session_path), 'status': 'completed',
                'completed_at': result['completed_at'], 'final_report_sha': file_digest(output / 'final_test.json')})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/tonguexpert_rsi_v1.yaml')
    parser.add_argument('--case-dir')
    parser.add_argument('--final-test', action='store_true')
    args = parser.parse_args()
    config, baseline = load_config(ROOT / args.config, ROOT)
    if args.final_test:
        final_test(config, baseline)
    elif args.case_dir:
        verify_case(config, baseline, args.case_dir)
    else:
        raise ValueError('Choose a fixed case or final locked test session')


if __name__ == '__main__':
    main()
