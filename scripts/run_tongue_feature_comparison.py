"""Feature-only four-model comparison; reuse compatible completed phenotype runs."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_transfer_comparison import MODEL_LABELS, run_with_oom_retry, write_json

METRICS = {'ACC': 'accuracy', 'AUC': 'auc', 'Precision': 'precision',
           'Recall': 'recall', 'F1-score': 'macro_f1'}
TASK_LABELS = {'coating_color': '苔色', 'body_color': '舌色', 'fissure': '裂紋嚴重度', 'toothmark': '齒痕嚴重度'}


def validate_completed_report(report, model, config, smoke):
    epochs = 1 if smoke else config['training']['phenotype_epochs']
    if (report['status'] != 'completed' or report['stage'] != 'phenotype' or
            report['model_name'] != model or report['smoke_test'] != smoke or report['epochs'] != epochs or
            report['task_definitions'] != config['tasks']):
        raise ValueError('Expected a completed matching tongue-feature experiment')
    if [item['epoch'] for item in report['history']] != list(range(1, epochs + 1)):
        raise ValueError('Tongue-feature history is incomplete')
    if not smoke and any(item['train']['num_samples'] != report['train_samples'] or
                         item['val']['num_samples'] != report['val_samples'] for item in report['history']):
        raise ValueError('Tongue-feature training omitted samples')


def aggregate_features(output, models, config, smoke=False):
    summaries, details, fixed_targets, frozen = [], [], None, None
    for model in models:
        stage = Path(output) / model / 'phenotype'
        report = json.loads((stage / 'report.json').read_text(encoding='utf-8'))
        validate_completed_report(report, model, config, smoke)
        evaluation = json.loads((stage / 'evaluation.json').read_text(encoding='utf-8'))
        if report['evaluation']['tasks'] != evaluation['metrics']['tasks'] or not evaluation['checkpoint_reloaded']:
            raise ValueError('Feature report disagrees with reloaded evaluation')
        if frozen is None:
            frozen = report['data_manifest_sha256']
        if frozen != report['data_manifest_sha256']:
            raise ValueError('Models used different tongue-feature manifests')
        with (stage / 'val_predictions.csv').open(encoding='utf-8', newline='') as handle:
            predictions = list(csv.DictReader(handle))
        targets = {(row['image_id'], row['task']): int(row['target']) for row in predictions}
        if len(targets) != len(predictions) or sum(value['num_targets'] for value in evaluation['metrics']['tasks'].values()) != len(targets):
            raise ValueError('Feature predictions are incomplete or duplicated')
        if len({image_id for image_id, task in targets}) != report['val_samples']:
            raise ValueError('Some tongue-feature validation images were omitted')
        if fixed_targets is None:
            fixed_targets = targets
        if targets != fixed_targets:
            raise ValueError('Models used different manually observed validation targets')
        tasks = evaluation['metrics']['tasks']
        for task, values in tasks.items():
            details.append({'model': MODEL_LABELS.get(model, model), 'task': task,
                            **{column: values[key] for column, key in METRICS.items()},
                            'known_val_labels': values['num_targets']})
        summaries.append({'model': MODEL_LABELS.get(model, model),
                          **{column: sum(value[key] for value in tasks.values()) / len(tasks)
                             if all(value[key] is not None for value in tasks.values()) else None
                             for column, key in METRICS.items()},
                          'train_samples': report['train_samples'], 'val_samples': report['val_samples'],
                          'epochs': report['epochs'], 'best_epoch': report['best_epoch']})
    output = Path(output)
    for name, entries in [('feature_summary', summaries), ('phenotype_metrics', details)]:
        with (output / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    result = {'scope': 'phenotype', 'status': 'completed', 'models': models, 'smoke_test': smoke,
              'data_manifest_sha256': frozen, 'evaluation_split': 'tonguexpert_fixed_validation',
              'test_evaluated': False, 'input_pipeline': 'original_image',
              'summary_definition': 'unweighted_mean_of_four_task_metrics_not_joint_accuracy',
              'feature_summary': summaries, 'phenotype_metrics': details}
    write_json(output / 'comparison.json', result)
    lines = ['# 四模型舌象特徵辨識', '',
             '短程整合測試，不作正式結果。' if smoke else '舌象模型完成設定 epochs，重新載入權重核對驗證指標。',
             '', f"TonguExpert 固定 {summaries[0]['train_samples']:,} train／{summaries[0]['val_samples']:,} val；原圖輸入。各任務僅評估人工標註已知的樣本。",
             '總表為四項任務指標的等權平均；ACC 不是四項特徵全部同時正確的比例。',
             'Precision／Recall／F1 在各任務內採 macro；AUC 為 macro OvR。', '',
             '| Model | Mean ACC | Mean AUC | Mean Precision | Mean Recall | Mean F1-score |',
             '|---|---:|---:|---:|---:|---:|']
    def formatted(row):
        return [f'{row[column]:.4f}' if column == 'AUC' and row[column] is not None else
                f'{100 * row[column]:.2f}%' if row[column] is not None else 'NA' for column in METRICS]
    for row in summaries:
        lines.append('| ' + ' | '.join([row['model'], *formatted(row)]) + ' |')
    lines.extend(['', '| Model | Task | ACC | AUC | Precision | Recall | F1-score | Known val labels |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    for row in details:
        lines.append('| ' + ' | '.join([row['model'], TASK_LABELS[row['task']], *formatted(row), str(row['known_val_labels'])]) + ' |')
    lines.extend(['', '裂紋、齒痕僅分類 light/severe；缺少病徵不存在的類別。NA 是缺失，未當作陰性。',
                  '驗證集亦用於選 checkpoint；不是獨立 test，也未排除所有同人不同照片或近似影像的可能。'])
    (output / 'COMPARISON.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result


def run(config_path=None, models=None, output_dir=None, smoke=False, aggregate_only=False):
    config_path = Path(config_path or ROOT / 'configs/tongue_features.yaml').resolve()
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if config.get('scope') != 'phenotype':
        raise ValueError('Use a tongue-feature config with scope: phenotype; legacy transfer requires --scope transfer')
    if not aggregate_only and config.get('training_enabled') is False:
        raise ValueError('Training is disabled while the new holdout and transfer plan are under review')
    models = models or list(config['models'])
    if not models or any(name not in config['models'] for name in models):
        raise ValueError('Unknown tongue-feature model')
    output = Path(output_dir or ROOT / (config['output_dir'] + ('_smoke' if smoke else ''))).resolve()
    if (output / 'constitution_metrics.csv').exists():
        raise ValueError('Choose a new feature output directory to preserve legacy constitution results')
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / 'config_snapshot.json'
    if snapshot.exists() and json.loads(snapshot.read_text(encoding='utf-8')) != config:
        raise ValueError('Output belongs to a different feature protocol')
    write_json(snapshot, config)
    if not aggregate_only:
        subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/prepare_tonguexpert.py'),
                        '--config', str(config_path)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        for model in models:
            stage = output / model / 'phenotype'
            previous = ROOT / config['reuse_run_dir'] / model / 'phenotype' if config.get('reuse_run_dir') and not smoke else stage
            if not (previous / 'report.json').exists():
                previous = stage
                command = [sys.executable, '-B', str(ROOT / 'scripts/train_transfer_stage.py'),
                           '--config', str(config_path), '--model', model, '--stage', 'phenotype', '--output-dir', str(stage)]
                if smoke:
                    command.append('--smoke-test')
                run_with_oom_retry(command, stage, 2 if smoke else config['training']['batch_size'], config['training']['min_batch_size'])
            report = json.loads((previous / 'report.json').read_text(encoding='utf-8'))
            validate_completed_report(report, model, config, smoke)
            checkpoint = previous / 'best.pt'
            command = [sys.executable, '-B', str(ROOT / 'scripts/eval_tongue_features.py'), '--config', str(config_path),
                       '--model', model, '--checkpoint', str(checkpoint), '--output-dir', str(stage)]
            if smoke:
                command.append('--smoke-test')
            stage.mkdir(parents=True, exist_ok=True)
            with (stage / 'evaluation.log').open('w', encoding='utf-8') as handle:
                subprocess.run(command, cwd=ROOT, check=True, stdout=handle, stderr=subprocess.STDOUT)
            evaluation = json.loads((stage / 'evaluation.json').read_text(encoding='utf-8'))
            write_json(stage / 'report.json', {**report, 'scope': 'phenotype', 'evaluation': evaluation['metrics'],
                                              'checkpoint_path': str(checkpoint.resolve()),
                                              'checkpoint_sha256': evaluation['checkpoint_sha256'],
                                              'reused_completed_training': previous != stage,
                                              'source_report': str((previous / 'report.json').resolve())})
    result = aggregate_features(output, models, config, smoke)
    write_json(output / 'run_status.json', {'status': 'completed', 'scope': 'phenotype', 'models': models, 'smoke_test': smoke})
    subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/verify_transfer_comparison.py'),
                    '--output-dir', str(output), *(['--smoke-test'] if smoke else [])], cwd=ROOT, check=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    result = run(args.config, args.models, args.output_dir, args.smoke_test, args.aggregate_only)
    print(json.dumps({'status': result['status'], 'scope': 'phenotype', 'models': result['models']}))


if __name__ == '__main__':
    main()
