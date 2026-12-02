"""Recompute the manuscript revision analyses from archived development evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluators.tonguexpert_ensemble import (bootstrap_scores, fuse, group_weights, intervals,
                                            metrics_for)
from scripts.run_segmentation_roi_four_segmenters import comparison
from scripts.run_tonguexpert_ensemble import require, sha256


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def ensemble_analysis(root, config):
    protocol_path = root / config['ensemble_config']
    protocol = yaml.safe_load(protocol_path.read_text(encoding='utf-8'))
    task_path = root / protocol['source_config']
    tasks = yaml.safe_load(task_path.read_text(encoding='utf-8'))['tasks']
    folder = root / protocol['output_dir']
    report_path = folder / 'development_methods.json'
    lock_path = folder / 'final_selection.json'
    report, lock = read(report_path), read(lock_path)
    members = protocol['members']
    require(report['status'] == 'development_complete' and report['test_model_inference'] is False
            and report['identity'] == lock['identity'] and sha256(report_path) == lock['report_sha256']
            and sha256(protocol_path) == lock['identity']['config_sha256']
            and sha256(task_path) == lock['identity']['source_config_sha256'],
            'Development report, class definition or lock changed')
    require(lock['selected'] == 'equal' and lock['members'] == members
            and lock['weights'] == [1 / len(members)] * len(members)
            and lock['test_used_for_selection'] is False, 'Expected the archived equal-weight lock')
    rows = report['rows']
    ids = [row['sample_id'] for row in rows]
    require(len(set(ids)) == len(rows) == protocol['development_count'], 'Unexpected development cohort')
    actual_known = {task: sum(row[task] >= 0 for row in rows) for task in tasks}
    require(actual_known == protocol['development_known'], 'Task support differs from the archived protocol')
    inputs = {str(path.relative_to(root)): sha256(path)
              for path in (protocol_path, task_path, report_path, lock_path)}
    arrays = []
    for name in members:
        path = folder / 'member_cache' / f'{name}.json'
        file_hash = sha256(path)
        payload = read(path)
        identity = payload['identity']
        require(file_hash == report['member_cache'][name]['sha256']
                and identity['sample_ids'] == ids and identity['protocol'] == lock['identity']
                and identity['tasks'] == tasks and identity['member'] == name
                and payload['body']['reference']['checkpoint_sha256'] == lock['identity']['checkpoint_sha256'][name],
                f'Probability cache failed provenance checks: {name}')
        inputs[str(path.relative_to(root))] = file_hash
        by_task = {task: np.asarray(payload['body']['probabilities'][task], dtype=np.float64)
                   for task in tasks}
        for task, values in by_task.items():
            require(values.shape == (len(rows), len(tasks[task]['classes']))
                    and np.isfinite(values).all() and (values >= 0).all()
                    and np.allclose(values.sum(1), 1, atol=1e-6, rtol=0),
                    f'Invalid probabilities: {name}/{task}')
        arrays.append(by_task)
    base_index = members.index(protocol['baseline'])
    excluded = config['excluded_member']
    require(excluded in members and len(members) == 4, 'Invalid leave-one-out configuration')
    subset = [index for index, member in enumerate(members) if member != excluded]
    stack = {task: np.stack([member[task] for member in arrays], axis=1) for task in tasks}
    schemes = {
        'baseline': arrays[base_index],
        'equal4': fuse(stack, lock['weights']),
        'equal3': fuse({task: values[:, subset] for task, values in stack.items()},
                       [1 / len(subset)] * len(subset)),
    }
    scores = {name: metrics_for(values, rows, tasks) for name, values in schemes.items()}
    for name, archived in (('baseline', 'baseline'), ('equal4', 'equal')):
        for task in tasks:
            require(scores[name]['tasks'][task]['confusion_matrix']
                    == report['metrics'][archived]['tasks'][task]['confusion_matrix'],
                    f'Archived confusion matrix does not reproduce: {name}/{task}')
        for metric, value in scores[name]['mean'].items():
            require(np.isclose(value, report['metrics'][archived]['mean'][metric], rtol=0, atol=1e-12),
                    f'Archived metric does not reproduce: {name}/{metric}')
    draws, seed = protocol['bootstrap_replicates'], protocol['seed']
    resample = group_weights(rows, draws, seed)
    bootstrap = {key: bootstrap_scores(values, rows, tasks, resample) for key, values in schemes.items()}
    pairs = {}
    for a, b in (('equal4', 'baseline'), ('equal3', 'baseline'), ('equal3', 'equal4')):
        ci = intervals(bootstrap[a], bootstrap[b])
        pair = {}
        for task in ('mean', *tasks):
            left, right = (scores[x]['mean'] if task == 'mean' else scores[x]['tasks'][task] for x in (a, b))
            pair[task] = {
                'delta': {key: left[key] - right[key] for key in scores[a]['mean']},
                'paired_intervals': ci[task],
            }
        pairs[f'{a}_minus_{b}'] = pair
    per_record = [
        {'sample_id': row['sample_id'], 'group_id': row['group_id'],
         'targets': {task: row[task] for task in tasks},
         'member_probabilities': {name: {task: arrays[j][task][i].tolist() for task in tasks}
                                  for j, name in enumerate(members)},
         'probabilities': {name: {task: values[task][i].tolist() for task in tasks}
                           for name, values in schemes.items()}}
        for i, row in enumerate(rows)
    ]
    return {
        'members': members, 'excluded_member': excluded, 'weights_equal4': lock['weights'],
        'weights_equal3': {members[i]: 1 / len(subset) for i in subset},
        'tasks': tasks, 'task_known': actual_known, 'images': len(rows),
        'image_groups': len({row['group_id'] for row in rows}), 'seed': seed, 'bootstrap_draws': draws,
        'metrics': scores, 'contrasts': pairs, 'records': per_record, 'source_sha256': inputs,
    }


def roi_and_coverage(root, config, task_names):
    paths = {key: root / config[key] for key in ('roi_report', 'four_segmenter_report', 'baseline_check_report')}
    parent, expanded, baseline = (read(path) for path in paths.values())
    require(parent['status'] == expanded['status'] == 'development_complete'
            and all(x['test_model_inference'] is False for x in (parent, expanded, baseline))
            and expanded['parent_report_sha256'] == sha256(paths['roi_report']),
            'Expected paired completed development reports')
    require(parent['original_reference'] == expanded['original_reference'],
            'Two ROI reports use different fixed references')
    fixed = parent['original_reference']
    require(set(fixed) == set(task_names), 'ROI task layout differs')
    seeds, epochs = parent['config']['seeds'], parent['config']['training']['epochs']
    require(seeds == [42, 43, 44] and epochs == 20, 'Unexpected ROI schedule')
    controls = parent['arms']['original']
    require(expanded['arms']['original']['runs'] == controls, 'Matched original runs differ')
    arms = {**expanded['arms'], 'roi_only': {'runs': parent['arms']['roi']}}
    traces = []
    decisions = {}
    for arm, member in arms.items():
        for seed, run in member['runs'].items():
            require([step['epoch'] for step in run['trace']] == list(range(1, epochs + 1))
                    and run['trace'][run['epoch'] - 1]['validation'] == run['validation'],
                    f'Incomplete trace: {arm}/{seed}')
            for step in run['trace']:
                for task in task_names:
                    measured = step['validation'][task]
                    require(measured['num_targets'] == fixed[task]['num_targets'],
                            f'Unpaired target count: {arm}/{seed}/{task}')
                    traces.append({
                        'arm': arm, 'seed': int(seed), 'epoch': step['epoch'], 'task': task,
                        'selected': step['epoch'] == run['epoch'], 'num_targets': measured['num_targets'],
                        'accuracy': measured['accuracy'], 'macro_f1': measured['macro_f1'],
                        'macro_recall': measured['recall'], 'training_loss': step['loss'],
                        'fixed_macro_f1': fixed[task]['macro_f1'],
                    })
        if arm == 'original':
            continue
        results = dict(comparison(arms, arm, seeds, fixed, final=final) for final in (False, True))
        archived = ({'selected': parent['decisions']['roi']} if arm == 'roi_only'
                    else expanded['decisions'][arm])
        for stage, known in archived.items():
            require(all(results[stage][key] == value for key, value in known.items()),
                    f'Archived paired effects do not reproduce: {arm}/{stage}')
        decisions[arm] = results

    audit = parent['audit']
    dev_known = {task: fixed[task]['num_targets'] for task in task_names}
    held = baseline['test_counts']['by_task']
    totals = {task: sum(audit['manual_class_counts'][task].values()) for task in task_names}
    training = {task: totals[task] - dev_known[task] - held[task] for task in task_names}
    coverage = [
        {'split': split, 'task': task, 'images': audit['historical_counts'][key]['images'],
         'observed': counts[task], 'missing': audit['historical_counts'][key]['images'] - counts[task]}
        for split, key, counts in [('train', 'train', training), ('development', 'val', dev_known),
                                  ('reserved inventory', 'test', held)]
        for task in task_names
    ]
    return {
        'scope': 'archived_development', 'seeds': seeds, 'epochs': epochs,
        'fixed_reference': fixed, 'traces': traces, 'contrasts': decisions, 'label_coverage': coverage,
        'overall_class_counts': audit['manual_class_counts'],
        'source_sha256': {str(path.relative_to(root)): sha256(path) for path in paths.values()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/peer_review_revision_v1.yaml')
    parser.add_argument('--output', type=Path, help='Write a separate report when repeating verification')
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    output = args.output or ROOT / config['output']
    require(not output.exists(), f'Output already exists: {output}')
    ensemble = ensemble_analysis(ROOT, config)
    roi = roi_and_coverage(ROOT, config, list(ensemble['tasks']))
    report = {'scope': 'exploratory_development_reanalysis', 'model_inference': False, 'training': False,
              'test_used_for_selection': False, 'config_sha256': sha256(config_path),
              'environment': {'python': sys.version.split()[0], 'numpy': np.__version__, 'pyyaml': yaml.__version__},
              'ensemble': ensemble, 'roi': roi}
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        file.write(payload + '\n')
    print(json.dumps({'report': str(output), 'means': {key: row['mean'] for key, row in ensemble['metrics'].items()},
                      'roi_arms': len(roi['contrasts']), 'roi_trace_rows': len(roi['traces'])}))


if __name__ == '__main__':
    main()

