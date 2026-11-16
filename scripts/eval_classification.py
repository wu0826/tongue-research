from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.tongue_dataset import load_project_config
from datasets.splits import split_manifest_digest
from datasets.transforms import preprocessing_digest
from evaluators import summarize_classification_metrics
from trainers import ClassificationTrainer


def independent_classification_metrics(predictions, targets, num_classes, class_names):
    """NumPy verification independent of the project's Python metric implementation."""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    if len(predictions) != len(targets) or not targets:
        raise ValueError('Evaluation requires matching, nonempty predictions and targets')
    for target, prediction in zip(targets, predictions):
        if not (0 <= target < num_classes and 0 <= prediction < num_classes):
            raise ValueError('Evaluation label outside the configured class range')
        matrix[target, prediction] += 1
    diagonal = matrix.diagonal().astype(float)
    precision = np.divide(diagonal, matrix.sum(axis=0), out=np.zeros(num_classes), where=matrix.sum(axis=0) != 0)
    recall = np.divide(diagonal, matrix.sum(axis=1), out=np.zeros(num_classes), where=matrix.sum(axis=1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(num_classes), where=precision + recall != 0)
    return {'accuracy': float(diagonal.sum() / len(targets)), 'precision': float(precision.mean()),
            'recall': float(recall.mean()), 'macro_f1': float(f1.mean()), 'confusion_matrix': matrix.tolist(),
            'per_class': [{'class_index': i, 'class_name': class_names[i], 'support': int(matrix[i].sum()),
                           'precision': float(precision[i]), 'recall': float(recall[i]), 'f1': float(f1[i])}
                          for i in range(num_classes)]}


def evaluate_checkpoint(config, project_root, checkpoint_path, output_dir, device=None):
    project_root, checkpoint_path, output_dir = Path(project_root), Path(checkpoint_path), Path(output_dir)
    config = copy.deepcopy(config)
    if config.get('feature_pipeline', {}).get('mode', 'original') != 'original':
        raise ValueError('This evaluator supports the original-image baseline only')
    if device is not None:
        config.setdefault('runtime', {})['device'] = device
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('split_manifest_sha256') != split_manifest_digest(config, project_root):
        raise ValueError('Checkpoint split manifest mismatch; evaluate with its frozen split')
    if checkpoint.get('preprocessing_sha256') != preprocessing_digest(config):
        raise ValueError('Checkpoint preprocessing mismatch; use the training configuration')
    trainer = ClassificationTrainer(config, project_root=project_root)
    trained_weights = checkpoint.get('class_weight_info', {})
    if bool(trained_weights.get('enabled')) != bool(trainer.class_weight_info.get('enabled')):
        raise ValueError('Checkpoint class weight policy differs from the evaluation configuration')
    if trained_weights.get('enabled'):
        for key in ('contract_version', 'train_label_sha256', 'num_samples', 'class_counts', 'class_weights'):
            if trained_weights.get(key) != trainer.class_weight_info.get(key):
                raise ValueError(f'Checkpoint train-only class weights mismatch: {key}; retrain old weighted models')
    if checkpoint.get('class_names') != trainer.class_names:
        raise ValueError('Checkpoint class mapping does not match the evaluation configuration')
    trainer.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    trainer.model.eval()
    _, val_loader = trainer._build_dataloaders()
    class_names = trainer.class_names or [str(index) for index in range(trainer.num_classes)]
    targets, predictions, rows = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            logits = trainer.model(batch['image'].to(trainer.device))['constitution_logits']
            if not torch.isfinite(logits).all():
                raise ValueError('Checkpoint produced non-finite validation logits')
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            for index, (target, prediction) in enumerate(zip(batch['label'].tolist(), probabilities.argmax(axis=1).tolist())):
                targets.append(target)
                predictions.append(prediction)
                rows.append({'image_id': batch['image_id'][index], 'image_path': batch['meta'][index]['image_path'],
                             'target': target, 'prediction': prediction, 'target_name': class_names[target],
                             'prediction_name': class_names[prediction], 'confidence': float(probabilities[index, prediction]),
                             **{f'probability_class_{label}': float(probabilities[index, label]) for label in range(trainer.num_classes)}})
    metrics = independent_classification_metrics(predictions, targets, trainer.num_classes, class_names)
    project_metrics = summarize_classification_metrics(predictions, targets, class_names, trainer.num_classes)
    for key in ('accuracy', 'precision', 'recall', 'macro_f1'):
        if abs(metrics[key] - project_metrics[key]) > 1e-9:
            raise AssertionError(f'Independent evaluation mismatch: {key}')
    if metrics['confusion_matrix'] != project_metrics['confusion_matrix']:
        raise AssertionError('Independent confusion matrix mismatch')
    reference = checkpoint.get('metrics', {}).get('val', {})
    full_reference = reference.get('num_samples') == len(targets)
    if full_reference:
        for key in ('accuracy', 'precision', 'recall', 'macro_f1'):
            if abs(metrics[key] - reference[key]) > 1e-9:
                raise AssertionError(f'Reloaded checkpoint does not reproduce saved validation: {key}')
        if metrics['confusion_matrix'] != reference['confusion_matrix']:
            raise AssertionError('Reloaded checkpoint does not reproduce saved confusion matrix')
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / 'val_predictions.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {'status': 'completed', 'split': 'val', 'test_evaluated': False,
              'checkpoint': str(checkpoint_path), 'checkpoint_epoch': checkpoint['epoch'], 'num_samples': len(rows),
              'metrics': metrics, 'independent_metrics_agree': True,
              'agrees_with_checkpoint_metrics': True if full_reference else None,
              'class_weight_info': trainer.class_weight_info,
              'split_manifest_sha256': split_manifest_digest(config, project_root),
              'preprocessing_sha256': preprocessing_digest(config),
              'predictions_file': str(output_dir / 'val_predictions.csv')}
    (output_dir / 'evaluation_report.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an original-image checkpoint on its frozen validation split.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_project_config(args.config.resolve())
    report = evaluate_checkpoint(config, ROOT, args.checkpoint, args.output_dir, args.device)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
