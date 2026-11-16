"""Re-evaluate a phenotype checkpoint on known manual TonguExpert labels only."""
import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.tongue_dataset import load_project_config
from datasets.tonguexpert import TransferDataset, file_digest, load_feature_registry
from evaluators.probability_metrics import probability_metrics
from models.tongue_features import load_feature_model
from trainers.transfer_trainer import atomic_json


def evaluate(config, model_name, checkpoint, output_dir, smoke=False):
    rows, metadata = load_feature_registry(config, ROOT)
    selected = [row for row in rows if row['split'] == 'val']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, state = load_feature_model(config, model_name, checkpoint, device, smoke)
    if state['data_manifest_sha256'] != metadata['manifest_sha256']:
        raise ValueError('Checkpoint used a different tongue-feature split')
    task_names = list(config['tasks'])
    dataset = TransferDataset(selected, task_names, config['preprocessing'], ROOT, False)
    truth, probabilities = {name: [] for name in task_names}, {name: [] for name in task_names}
    predictions = []
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0):
            outputs = model(batch['image'].to(device))
            for task_index, task in enumerate(task_names):
                scores = torch.softmax(outputs[task].float(), 1).cpu().tolist()
                for row_index, scores_row in enumerate(scores):
                    target = int(batch['targets'][row_index, task_index])
                    if target < 0:
                        continue
                    truth[task].append(target)
                    probabilities[task].append(scores_row)
                    predictions.append({'image_id': batch['image_id'][row_index], 'task': task,
                                        'target': target, 'prediction': max(range(len(scores_row)), key=scores_row.__getitem__),
                                        **{f'probability_{index}': value for index, value in enumerate(scores_row)}})
    metrics = {name: probability_metrics(truth[name], probabilities[name], spec['classes'])
               for name, spec in config['tasks'].items()}
    if not smoke and metrics != state['metrics']['val']['tasks']:
        raise AssertionError('Re-evaluated tongue-feature metrics differ from the saved best checkpoint')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fields = ['image_id', 'task', 'target', 'prediction'] + [f'probability_{index}' for index in
              range(max(len(spec['classes']) for spec in config['tasks'].values()))]
    with (output / 'val_predictions.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)
    result = {'scope': 'phenotype', 'status': 'completed', 'model_name': model_name, 'epoch': state['epoch'],
              'fingerprint': state['fingerprint'], 'data_manifest_sha256': metadata['manifest_sha256'],
              'checkpoint_path': str(Path(checkpoint).resolve()), 'checkpoint_sha256': file_digest(checkpoint),
              'checkpoint_reloaded': True, 'smoke_test': smoke, 'test_evaluated': False,
              'metrics': {'num_samples': len(selected), 'tasks': metrics,
                          'macro_f1': sum(value['macro_f1'] for value in metrics.values()) / len(metrics)}}
    atomic_json(output / 'evaluation.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tongue_features.yaml')
    parser.add_argument('--model', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    evaluate(load_project_config(args.config), args.model, args.checkpoint, args.output_dir, args.smoke_test)
    print(json.dumps({'status': 'completed', 'scope': 'phenotype', 'model': args.model}))


if __name__ == '__main__':
    main()
