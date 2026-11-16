"""Compare tongue features by default; legacy transfer requires --scope transfer."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL_LABELS = {'vit_b_16': 'ViT-B/16', 'resnet50': 'ResNet50',
                'efficientnet_v2_s': 'EfficientNetV2-S', 'convnext_tiny': 'ConvNeXt-Tiny'}
OOM_EXIT_CODE = 42


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def run_with_oom_retry(command, stage_dir, batch_size, minimum, run_process=subprocess.run):
    """Only CUDA OOM triggers a smaller physical batch and an optimizer-state resume."""
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    retry_file = stage_dir / 'attempts.json'
    attempts = json.loads(retry_file.read_text(encoding='utf-8')) if retry_file.exists() else []
    if attempts:
        batch_size = int(attempts[-1]['batch_size'])
        if attempts[-1]['exit_code'] == OOM_EXIT_CODE and batch_size > minimum:
            batch_size = max(minimum, batch_size // 2)
    while True:
        invocation = [*command, '--batch-size', str(batch_size), '--resume']
        log_path = stage_dir / f'attempt_{len(attempts) + 1:02d}_batch{batch_size}.log'
        with log_path.open('w', encoding='utf-8') as handle:
            result = run_process(invocation, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                 env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        attempts.append({'batch_size': batch_size, 'exit_code': result.returncode,
                         'log': str(log_path), 'resume_requested': True})
        write_json(retry_file, attempts)
        if result.returncode == 0:
            return attempts
        if result.returncode != OOM_EXIT_CODE or batch_size <= minimum:
            raise RuntimeError(f'Stage failed (exit {result.returncode}); inspect {log_path}')
        batch_size = max(minimum, batch_size // 2)
        print(json.dumps({'status': 'oom_retry', 'batch_size': batch_size, 'stage_dir': str(stage_dir)}), flush=True)


def aggregate(output, models, smoke=False):
    output = Path(output)
    rows, feature_rows = [], []
    frozen, fixed_targets = None, None
    for model in models:
        reports = {}
        for stage in ('phenotype', 'constitution'):
            report_path = output / model / stage / 'report.json'
            report = json.loads(report_path.read_text(encoding='utf-8'))
            if report['status'] != 'completed' or report['smoke_test'] != smoke:
                raise ValueError(f'Incomplete or mismatched experiment: {report_path}')
            if not smoke and report['epochs'] != 100:
                raise ValueError('Formal comparison requires 100 completed epochs per stage')
            if not smoke:
                if [entry['epoch'] for entry in report['history']] != list(range(1, 101)):
                    raise ValueError('Training history must contain every required epoch')
                if any(entry['train']['num_samples'] != report['train_samples'] or
                       entry['val']['num_samples'] != report['val_samples'] for entry in report['history']):
                    raise ValueError('Formal training or validation omitted samples')
            if report['model_name'] != model:
                raise ValueError('Model identity mismatch')
            if frozen is None:
                frozen = report['data_manifest_sha256']
            if report['data_manifest_sha256'] != frozen:
                raise ValueError('Models used different phenotype splits')
            reports[stage] = report
        phenotype, constitution = reports['phenotype'], reports['constitution']
        with (output / model / 'constitution/val_predictions.csv').open(encoding='utf-8', newline='') as handle:
            predictions = list(csv.DictReader(handle))
        targets = {row['image_id']: int(row['target']) for row in predictions}
        if len(predictions) != len(targets) or len(targets) != constitution['val_samples']:
            raise ValueError('Validation predictions are incomplete or duplicated')
        if fixed_targets is None:
            fixed_targets = targets
        if targets != fixed_targets:
            raise ValueError('Models were evaluated on different target images or labels')
        source = output / model / 'phenotype' / 'best.pt'
        if hashlib.sha256(source.read_bytes()).hexdigest() != constitution['source_checkpoint_sha256']:
            raise ValueError('Transferred phenotype checkpoint changed after training')
        metrics = constitution['evaluation']['tasks']['constitution']
        rows.append({'model': MODEL_LABELS.get(model, model), 'ACC': metrics['accuracy'], 'AUC': metrics['auc'],
                     'Precision': metrics['precision'], 'Recall': metrics['recall'], 'F1-score': metrics['macro_f1'],
                     'best_epoch': constitution['best_epoch'], 'epochs': constitution['epochs'],
                     'train_samples': constitution['train_samples'], 'val_samples': constitution['val_samples'],
                     'batch_size': constitution['batch_size'], 'AMP': constitution['precision_training']})
        for task, values in phenotype['evaluation']['tasks'].items():
            feature_rows.append({'model': MODEL_LABELS.get(model, model), 'task': task,
                                 'ACC': values['accuracy'], 'AUC': values['auc'], 'Precision': values['precision'],
                                 'Recall': values['recall'], 'F1-score': values['macro_f1'],
                                 'known_val_labels': values['num_targets'], 'best_epoch': phenotype['best_epoch']})
    for name, entries in [('constitution_metrics', rows), ('phenotype_metrics', feature_rows)]:
        with (output / f'{name}.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    payload = {'status': 'completed', 'smoke_test': smoke, 'input_pipeline': 'original_image',
               'evaluation_split': 'fixed_original_validation', 'test_evaluated': False,
               'precision_recall_f1_average': 'macro_all_classes', 'auc_definition': 'macro_one_vs_rest',
               'selection': 'highest_validation_macro_f1_first_tie', 'data_manifest_sha256': frozen,
               'constitution_metrics': rows, 'phenotype_metrics': feature_rows}
    write_json(output / 'comparison.json', payload)
    lines = ['# 四模型兩階段遷移學習比較', '',
             '短程整合測試（不可當成正式結果）。' if smoke else '每個模型的舌象預訓練、體質微調各完成 100 epochs；以驗證 Macro-F1 選取 checkpoint。',
             '', '原始影像輸入；原資料集固定訓練 493／驗證 55 張。表中為驗證結果，尚未使用獨立測試集。',
             'Precision、Recall、F1-score 為八類 macro 平均；AUC 為機率計算的 multiclass macro OvR。', '',
             '| Model | ACC | AUC | Precision | Recall | F1-score | Best epoch |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        values = [f"{100 * row[key]:.2f}%" if row[key] is not None else 'NA'
                  for key in ('ACC', 'AUC', 'Precision', 'Recall', 'F1-score')]
        lines.append('| ' + ' | '.join([row['model'], *values, str(row['best_epoch'])]) + ' |')
    lines.extend(['', '此比較控制資料切分、輸入解析度與共同訓練設定；不代表各架構已完成最佳超參數搜尋。',
                  '驗證資料亦用於 checkpoint 選擇，數據不能視為獨立測試效能或臨床診斷效能。'])
    (output / 'COMPARISON.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--scope', choices=['phenotype', 'transfer'], default='phenotype')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    if args.scope == 'phenotype':
        sys.path.insert(0, str(ROOT))
        from scripts.run_tongue_feature_comparison import run
        run(args.config, args.models, args.output_dir, args.smoke_test, args.aggregate_only)
        return
    args.config = args.config or ROOT / 'configs/transfer_comparison.yaml'
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if config.get('scope') == 'phenotype':
        raise ValueError('A feature-only configuration cannot run the legacy constitution stage')
    models = args.models or list(config['models'])
    if not models or any(model not in config['models'] for model in models):
        raise ValueError('Requested model is absent from config')
    output = args.output_dir or ROOT / (config['output_dir'] + ('_smoke' if args.smoke_test else ''))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / 'config_snapshot.json'
    if snapshot.exists() and json.loads(snapshot.read_text(encoding='utf-8')) != config:
        raise ValueError('Output directory belongs to another configuration; choose a new output directory')
    write_json(snapshot, config)
    if not args.aggregate_only:
        subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/prepare_tonguexpert.py'),
                        '--config', str(args.config.resolve())], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        for model in models:
            for stage in ('phenotype', 'constitution'):
                stage_dir = output / model / stage
                command = [sys.executable, '-B', str(ROOT / 'scripts/train_transfer_stage.py'),
                           '--config', str(args.config.resolve()), '--model', model,
                           '--stage', stage, '--output-dir', str(stage_dir)]
                if stage == 'constitution':
                    command.extend(['--source-checkpoint', str(output / model / 'phenotype/best.pt')])
                if args.smoke_test:
                    command.append('--smoke-test')
                write_json(output / 'run_status.json', {'status': 'running', 'model': model,
                                                       'stage': stage, 'smoke_test': args.smoke_test})
                run_with_oom_retry(command, stage_dir, 2 if args.smoke_test else config['training']['batch_size'],
                                   config['training']['min_batch_size'])
    result = aggregate(output, models, args.smoke_test)
    write_json(output / 'run_status.json', {'status': 'completed', 'models': models, 'smoke_test': args.smoke_test})
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
