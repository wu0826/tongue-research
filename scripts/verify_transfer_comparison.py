"""Independently recompute all five metrics from exported validation probabilities."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score


def verify(output, smoke=False):
    output = Path(output)
    comparison = json.loads((output / 'comparison.json').read_text(encoding='utf-8'))
    snapshot = json.loads((output / 'config_snapshot.json').read_text(encoding='utf-8'))
    if comparison['smoke_test'] != smoke:
        raise ValueError('Requested verification mode differs from the experiment')
    checks = []
    stages = ('phenotype',) if comparison.get('scope') == 'phenotype' else ('phenotype', 'constitution')
    for model in comparison.get('models', list(snapshot['models'])):
        for stage in stages:
            directory = output / model / stage
            report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
            evaluation = json.loads((directory / 'evaluation.json').read_text(encoding='utf-8'))
            with (directory / 'val_predictions.csv').open(encoding='utf-8', newline='') as handle:
                rows = list(csv.DictReader(handle))
            if report['evaluation'] != evaluation['metrics'] or not evaluation['checkpoint_reloaded']:
                raise AssertionError(f'Inconsistent checkpoint evaluation: {directory}')
            for task, specification in report['task_definitions'].items():
                records = [row for row in rows if row['task'] == task]
                classes = len(specification['classes'])
                truth = np.array([int(row['target']) for row in records])
                probabilities = np.array([[float(row[f'probability_{index}']) for index in range(classes)] for row in records])
                predicted = probabilities.argmax(1)
                np.testing.assert_array_equal(predicted, [int(row['prediction']) for row in records])
                precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, labels=list(range(classes)),
                                                                          average='macro', zero_division=0)
                aucs = [roc_auc_score(truth == index, probabilities[:, index])
                        if (truth == index).any() and (truth != index).any() else None for index in range(classes)]
                auc = float(np.mean(aucs)) if all(value is not None for value in aucs) else None
                actual = {'accuracy': accuracy_score(truth, predicted), 'precision': precision,
                          'recall': recall, 'macro_f1': f1, 'auc': auc}
                expected = report['evaluation']['tasks'][task]
                for key, value in actual.items():
                    if value is None:
                        if expected[key] is not None:
                            raise AssertionError(f'{model}/{stage}/{task}/{key} should be undefined')
                    else:
                        np.testing.assert_allclose(value, expected[key], rtol=0, atol=1e-12)
                np.testing.assert_array_equal(confusion_matrix(truth, predicted, labels=list(range(classes))),
                                              expected['confusion_matrix'])
                checks.append({'model': model, 'stage': stage, 'task': task, 'samples': len(records),
                               'status': 'passed', 'metrics': actual})
    result = {'status': 'passed', 'scope': comparison.get('scope', 'transfer'), 'smoke_test': smoke, 'reference': 'sklearn.metrics',
              'checks': checks, 'task_evaluations_checked': len(checks)}
    (output / 'independent_verification.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/transfer_comparison_v1'))
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    result = verify(args.output_dir, args.smoke_test)
    print(json.dumps({'status': result['status'], 'task_evaluations_checked': result['task_evaluations_checked']}))


if __name__ == '__main__':
    main()
