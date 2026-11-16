"""Audit existing development predictions only; no test images or labels for selection."""
import argparse
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.tonguexpert import file_digest
from datasets.tonguexpert_rsi import atomic_json, csv_rows, load_config, prepare_data, read_json, write_csv
from evaluators.tonguexpert_rsi import metrics_from_predictions


def analyze(config, baseline):
    rows, _, _ = prepare_data(config, baseline, ROOT)
    val = {r['sample_id']: r for r in rows if r['split'] == 'val'}
    expected = {(sid, t, int(row[t])) for sid, row in val.items() for t in baseline['tasks'] if int(row[t]) >= 0}
    errors, summaries = [], []
    for name in config['models']:
        directory = ROOT / config['historical_output'] / name
        pair = read_json(directory / 'pair_result.json')
        case = ROOT / pair['groups']['TonguExpertDatabase']
        source = case / 'epoch100_predictions.csv'
        predictions = csv_rows(source)
        actual = [(r['image_id'], r['task'], int(r['target'])) for r in predictions]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError('Historical predictions do not match current TonguExpert development targets')
        tasks, metrics = metrics_from_predictions(predictions, baseline['tasks'])
        confidence, wrong_confidence, nll = [], [], []
        for item in predictions:
            task = item['task']
            p = [float(item[f'probability_{i}']) for i in range(len(baseline['tasks'][task]['classes']))]
            prediction, target = max(range(len(p)), key=lambda i: p[i]), int(item['target'])
            confidence.append(max(p))
            if prediction != target:
                wrong_confidence.append(max(p))
                errors.append({'model': name, 'image_id': item['image_id'], 'task': task,
                               'target': baseline['tasks'][task]['classes'][target],
                               'prediction': baseline['tasks'][task]['classes'][prediction],
                               'confidence': max(p), 'image_path': val[item['image_id']]['image_path'],
                               'scope': 'historical_development_only_not_ground_truth_relabeling'})
        report = read_json(case / 'report.json')
        summaries.append({'model': name, 'fixed100_metrics_recomputed': metrics, 'tasks': tasks,
                          'train_loss_first': report['history'][0]['train']['loss'],
                          'train_loss_last': report['history'][-1]['train']['loss'],
                          'historical_best_epoch_by_F1': report['best_epoch'],
                          'mean_wrong_confidence': statistics.mean(wrong_confidence) if wrong_confidence else None,
                          'prediction_sha': file_digest(source),
                          'hypotheses': ['regularization strength', 'head optimization', 'confidence smoothing',
                                         'weight-averaging stability', 'small-pose invariance'],
                          'causality_established': False})
    destination = ROOT / config['output_dir'] / 'diagnostics'
    atomic_json(destination / 'historical_development.json', {'models': summaries,
                'error_count': len(errors), 'test_evaluated': False,
                'note': '143 validation images have been used historically; exploratory diagnostic only; no labels changed'})
    if errors:
        write_csv(destination / 'historical_errors.csv', errors)
    print(f'Historical development audited; {len(errors)} task errors retained, test unopened.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/tonguexpert_rsi_v1.yaml')
    args = parser.parse_args()
    config, baseline = load_config(ROOT / args.config, ROOT)
    analyze(config, baseline)
