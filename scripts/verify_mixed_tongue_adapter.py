"""Check all candidate samples and four real encoders; optimize synthetic data only."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.mixed_tongue import load_mixed_config, load_mixed_registry, MixedTongueDataset, mixed_collate, TONGUEXPERT, SHEZHEN
from trainers.mixed_tongue import build_mixed_model, mixed_loss
from trainers.precision import PrecisionPolicy
from trainers.transfer_trainer import task_weights, seed_all, atomic_json


def verify(config_path, models=None, device=None):
    config, baseline, policy = load_mixed_config(config_path, ROOT)
    torch.set_num_threads(1)
    seed_all(config['seed'])
    rows, metadata = load_mixed_registry(config, baseline, ROOT)
    tasks = list(baseline['tasks'])
    dataset = MixedTongueDataset(rows, tasks, config['preprocessing'], ROOT, policy['native_classes'],
                                policy['ignored_native_ids'], config['adapter']['num_queries'])
    examples, counts, max_objects, total_objects = {}, Counter(), 0, 0
    for index in range(len(dataset)):
        sample = dataset[index]
        if not torch.isfinite(sample['image']).all() or sample['image'].shape != (3, 224, 224):
            raise AssertionError('Invalid mixed image tensor')
        boxes = sample['objects']['boxes']
        if not torch.isfinite(boxes).all() or (boxes < 0).any() or (boxes > 1).any() or (boxes[:, 2:] <= boxes[:, :2]).any():
            raise AssertionError('Invalid transformed boxes')
        max_objects = max(max_objects, len(boxes))
        total_objects += len(boxes)
        row = rows[index]
        counts[row['source_dataset'] + '/' + row['split']] += 1
        if row['split'] == 'train':
            examples.setdefault(sample['source_dataset'], sample)
    real_batch = mixed_collate([examples[TONGUEXPERT], examples[SHEZHEN]])
    weights, _ = task_weights([row for row in rows if row['split'] == 'train' and row['source_dataset'] == TONGUEXPERT], baseline['tasks'])
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    weights = {key: value.to(device) for key, value in weights.items()}
    checks = []
    for name in models or list(baseline['models']):
        seed_all(config['seed'])
        model = build_mixed_model(config, baseline, policy, name, ROOT).to(device)
        precision = PrecisionPolicy(config['training']['precision'], device)
        model.eval()
        with torch.no_grad():
            output = model(real_batch['image'].to(device))
            real_loss, _ = mixed_loss(output, real_batch, tasks, weights, config['adapter'])
        # No real image or label is used for these backward/optimizer checks.
        synthetic = {'image': torch.rand(2, 3, 224, 224, device=device),
                     'targets': torch.tensor([[0] * len(tasks), [-100] * len(tasks)]),
                     'source_dataset': [TONGUEXPERT, SHEZHEN],
                     'objects': [{'labels': torch.empty(0, dtype=torch.long), 'boxes': torch.empty(0, 4)},
                                 {'labels': torch.tensor([0]), 'boxes': torch.tensor([[.1, .2, .8, .9]])}]}
        model.train()
        gradients = {}
        for index, source in enumerate(synthetic['source_dataset']):
            model.zero_grad(set_to_none=True)
            batch = {key: value[index:index+1] for key, value in synthetic.items()}
            with precision.autocast():
                output = model(batch['image'])
                loss, _ = mixed_loss(output, batch, tasks, weights, config['adapter'])
            loss.backward()
            gradient = next(parameter.grad for parameter in model.backbone.parameters() if parameter.grad is not None)
            if not torch.isfinite(gradient).all() or not (gradient != 0).any():
                raise AssertionError('Source does not deliver a finite encoder gradient')
            gradients[source] = True
        model.zero_grad(set_to_none=True)
        optimizer = torch.optim.AdamW(model.parameter_groups(config['training']['backbone_lr'], config['training']['head_lr']))
        before = model.native_classes.weight.detach().clone()
        with precision.autocast():
            output = model(synthetic['image'])
            loss, _ = mixed_loss(output, synthetic, tasks, weights, config['adapter'])
        precision.step(loss, optimizer, model.parameters(), config['training']['grad_clip_norm'])
        if torch.equal(before, model.native_classes.weight.detach()):
            raise AssertionError('Synthetic optimizer did not update the auxiliary head')
        checks.append({'model': name, 'status': 'passed', 'pretrained_imagenet': model.backbone.describe()['used_pretrained'],
                       'real_forward_loss_finite': bool(torch.isfinite(real_loss)), 'source_encoder_gradients': gradients,
                       'synthetic_optimizer_step': True, 'precision': precision.mode})
        del model, optimizer, output, loss, real_loss, gradient, before
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        print(json.dumps({'checked_model': name, 'status': 'passed'}), flush=True)
    result = {'status': 'passed', 'images_checked': len(rows), 'source_counts': dict(counts),
              'native_objects_checked': total_objects, 'max_native_objects_per_image': max_objects,
              'num_queries': config['adapter']['num_queries'], 'models': checks,
              'data_manifest_sha256': metadata['manifest_sha256'], 'real_data_optimizer_steps': 0,
              'formal_training_started': False, 'test_evaluated': False,
              'training_enabled': config['training_enabled'], 'training_ready': config['training_ready']}
    atomic_json(ROOT / config['output_dir'] / 'adapter_verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/mixed_tongue_3000.yaml')
    parser.add_argument('--models', nargs='+')
    parser.add_argument('--device')
    args = parser.parse_args()
    print(json.dumps(verify(args.config, args.models, args.device)), flush=True)
