"""Compare fixed equal and out-of-fold shared predictions from the same development cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluators.tonguexpert_ensemble import EPSILON, group_weights, intervals


def read_record(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def difference_report(directory):
    report, report_hash = read_record(directory / 'development_methods.json')
    lock, lock_hash = read_record(directory / 'final_selection.json')
    protocol, protocol_hash = read_record(directory / 'protocol.json')
    predictions, prediction_hash = read_record(directory / 'development_predictions.json')
    require(report['status'] == 'development_complete' and report['test_model_inference'] is False
            and lock['test_used_for_selection'] is False and lock['selected'] == 'equal'
            and lock['report_sha256'] == report_hash and lock['protocol_sha256'] == protocol_hash
            and report['development_predictions_sha256'] == prediction_hash,
            'Expected intact development predictions, protocol, report, and original lock')
    rows, config = protocol['rows'], protocol['config']
    require(rows == report['rows'] and config == report['config'] and len(rows) == len(predictions),
            'Development archive and prediction count differ')
    tasks = tuple(report['metrics']['equal']['tasks'])
    for row, record in zip(rows, predictions, strict=True):
        require(all(row[key] == record[key] for key in ('sample_id', 'group_id', 'fold'))
                and {task: row[task] for task in tasks} == record['targets'],
                'Prediction ordering, fold, or targets differ from the archived protocol')
    for group in {row['group_id'] for row in rows}:
        require(len({row['fold'] for row in rows if row['group_id'] == group}) == 1,
                'An image group crosses held-out fusion folds')

    weights = group_weights(rows, config['bootstrap_replicates'], config['seed'])
    metrics = ('accuracy', 'nll')
    schemes = ('equal', 'shared')
    estimates = {name: {} for name in schemes}
    bootstrap = {name: {} for name in schemes}
    coverage = {}
    for task in tasks:
        targets = np.array([row[task] for row in rows])
        known = targets >= 0
        require(np.all(known | (targets == -100)), 'Unknown target encoding differs from the archive')
        observed = targets[known]
        coverage[task] = int(known.sum())
        task_weights = weights[:, known]
        denominator = task_weights.sum(axis=1)
        for name in schemes:
            values = np.asarray([record['probabilities'][name][task] for record in predictions])
            reference = report['metrics'][name]['tasks'][task]
            classes = len(reference['per_class'])
            require(values.shape == (len(rows), classes) and np.all(np.isfinite(values))
                    and np.all((values >= 0) & (values <= 1)) and np.allclose(values.sum(axis=1), 1)
                    and set(observed) == set(range(classes)), f'Invalid {name} predictions for {task}')
            subset = values[known]
            per_image = {'accuracy': subset.argmax(axis=1) == observed,
                         'nll': -np.log(np.maximum(subset[np.arange(coverage[task]), observed], EPSILON))}
            estimates[name][task] = {key: float(values.mean()) for key, values in per_image.items()}
            for metric in metrics:
                require(np.isclose(estimates[name][task][metric], reference[metric], atol=1e-12, rtol=0),
                        f'{name}/{task}/{metric} differs from the archived result')
            with np.errstate(invalid='ignore', divide='ignore'):
                bootstrap[name][task] = {key: (task_weights * values).sum(axis=1) / denominator
                                         for key, values in per_image.items()}

    for name in schemes:
        estimates[name]['mean'] = {key: float(np.mean([estimates[name][task][key] for task in tasks]))
                                    for key in metrics}
        bootstrap[name]['mean'] = {key: np.mean([bootstrap[name][task][key] for task in tasks], axis=0)
                                   for key in metrics}
    paired = intervals(bootstrap['equal'], bootstrap['shared'])
    previous = report['paired']['shared_vs_equal']['mean']['accuracy']
    require(paired['mean']['accuracy']['valid_draws'] == previous['valid_draws']
            and np.allclose(paired['mean']['accuracy']['ci95'], -np.asarray(previous['ci95'])[::-1],
                            atol=1e-12, rtol=0), 'Paired accuracy disagrees with the archived reverse contrast')

    result = {task: {
        key: {'equal': estimates['equal'][task][key], 'shared': estimates['shared'][task][key],
              'delta': estimates['equal'][task][key] - estimates['shared'][task][key], **paired[task][key]}
        for key in metrics} for task in (*tasks, 'mean')}
    draws = []
    for index in range(len(weights)):
        entry = {'draw': index + 1}
        for name in schemes:
            for metric in metrics:
                value = bootstrap[name]['mean'][metric][index]
                entry[f'{name}_{metric}'] = float(value) if np.isfinite(value) else None
        draws.append(entry)
    return {
        'scope': 'exploratory_development_fixed_predictions_and_fitted_fold_weights',
        'training': False, 'model_inference': False, 'test_used_for_selection': False,
        'source_sha256': {'development_methods.json': report_hash, 'final_selection.json': lock_hash,
                          'protocol.json': protocol_hash, 'development_predictions.json': prediction_hash},
        'image_count': len(rows), 'image_groups': len({row['group_id'] for row in rows}),
        'seed': config['seed'], 'requested_draws': len(weights), 'task_coverage': coverage,
        'contrast': 'equal_minus_out_of_fold_shared', 'scores': result, 'mean_score_draws': draws,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ensemble-dir', type=Path, default=ROOT / 'outputs/tonguexpert_ensemble_v1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = difference_report(args.ensemble_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write('\n')
    print(json.dumps(result['scores']['mean']))


if __name__ == '__main__':
    main()
