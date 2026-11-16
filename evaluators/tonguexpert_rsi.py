"""Prespecified ACC-first acceptance and bounded evidence-linked proposal rules."""
import copy
import itertools
import statistics

from .probability_metrics import probability_metrics


METRICS = {'ACC': 'accuracy', 'AUC': 'auc', 'Precision': 'precision', 'Recall': 'recall', 'F1-score': 'macro_f1'}
EVIDENCE = {'head_lr': ['adamw'], 'weight_decay': ['adamw'], 'dropout': ['dropout'],
            'label_smoothing': ['smoothing', 'ce'], 'ema_decay': ['ema'], 'rotation_degrees': ['rotation']}


def aggregate(tasks):
    if not tasks:
        raise ValueError('No manually known targets')
    return {name: (statistics.mean(row[key] for row in tasks.values())
                   if all(row[key] is not None for row in tasks.values()) else None)
            for name, key in METRICS.items()}


def candidate(name, overrides, parents=None):
    if not set(overrides) <= set(EVIDENCE):
        raise ValueError('Unreviewed change attempted')
    return {'id': name, 'overrides': overrides, 'parents': parents or ['baseline'],
            'evidence': sorted({item for key in overrides for item in EVIDENCE[key]}),
            'review': 'RSI_EXPERIMENT.md: literature applicability reviewed before implementation',
            'limitations': 'General-method evidence; TonguExpert gains and selected values remain hypotheses'}


def apply_candidate(config, proposal):
    result = copy.deepcopy(config)
    for key, value in proposal['overrides'].items():
        if key == 'rotation_degrees':
            result['preprocessing']['augmentations'][key] = value
        else:
            result['training'][key] = value
    return result


def compare(candidate_results, baseline_results, rules, confirmation=False):
    if len(candidate_results) != len(baseline_results) or not candidate_results:
        raise ValueError('Expected paired results')
    for new, old in zip(candidate_results, baseline_results):
        if new['pairing'] != old['pairing']:
            raise ValueError('Different folds, seeds, initialization, batch or exposure')
    deltas = [new['metrics']['ACC'] - old['metrics']['ACC'] for new, old in zip(candidate_results, baseline_results)]
    f1 = statistics.mean(new['metrics']['F1-score'] - old['metrics']['F1-score'] for new, old in zip(candidate_results, baseline_results))
    tasks = baseline_results[0]['tasks']
    recall = {task: statistics.mean(new['tasks'][task]['recall'] - old['tasks'][task]['recall']
                                  for new, old in zip(candidate_results, baseline_results)) for task in tasks}
    mean_gain, wins = statistics.mean(deltas), sum(value > 1e-12 for value in deltas)
    gain_floor = rules['confirmation_minimum_accuracy_gain'] if confirmation else rules['minimum_accuracy_gain']
    min_wins = rules['confirmation_minimum_winning_seeds'] if confirmation else rules['minimum_winning_folds']
    gain_ok = mean_gain > gain_floor + 1e-12 if confirmation else mean_gain >= gain_floor - 1e-12
    safeguards = f1 >= rules['minimum_macro_f1_gain'] - 1e-12 and min(recall.values()) >= -rules['maximum_task_recall_drop'] - 1e-12
    return {'mean_accuracy_gain': mean_gain, 'paired_accuracy_gains': deltas, 'winning_pairs': wins,
            'mean_f1_gain': f1, 'task_recall_gains': recall, 'safeguards_passed': safeguards,
            'accepted': gain_ok and wins >= min_wins and safeguards,
            'interpretation': 'Prespecified engineering screen, not a significance test'}


def combinations(single_results, rules):
    # Bounded, reproducible feedback policy. No val/test metrics can enter this function.
    eligible = [row for row in single_results if row['decision']['mean_accuracy_gain'] > 0
                and row['decision']['safeguards_passed']]
    eligible.sort(key=lambda row: (-row['decision']['mean_accuracy_gain'], -row['decision']['mean_f1_gain'], row['proposal']['id']))
    result = []
    for count in (2, 3):
        if len(eligible) >= count and len(result) < rules['max_combinations']:
            parents = [r['proposal']['id'] for r in eligible[:count]]
            overrides = {key: value for row in eligible[:count] for key, value in row['proposal']['overrides'].items()}
            result.append(candidate('G_combo2' if count == 2 else 'H_combo3', overrides, parents))
    return result


def choose_search(results):
    accepted = [row for row in results if row['decision']['accepted']]
    return sorted(accepted, key=lambda row: (-row['decision']['mean_accuracy_gain'],
                  -row['decision']['mean_f1_gain'], row['proposal']['id']))[0]['proposal'] if accepted else candidate('baseline', {})


def metrics_from_predictions(records, tasks):
    result = {}
    for task, spec in tasks.items():
        rows = [r for r in records if r['task'] == task]
        if rows:
            result[task] = probability_metrics([int(r['target']) for r in rows],
                [[float(r[f'probability_{i}']) for i in range(len(spec['classes']))] for r in rows], spec['classes'])
    if set(result) != set(tasks):
        raise ValueError('An entire task lacks observed targets')
    return result, aggregate(result)
