"""Audit, smoke-test, or train isolated preprocessing ablations (train/val only)."""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import random
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.image_preprocessing import ImagePreprocessor
from datasets.instance_augmentation import instaboost_settings
from datasets.splits import read_split_manifest, split_manifest_digest
from datasets.tongue_dataset import build_train_val_datasets, load_project_config
from datasets.transforms import preprocessing_digest


def effective_config(matrix: dict, task: str, variant: str, output: Path) -> dict:
    task_settings = matrix['tasks'][task]
    config = copy.deepcopy(load_project_config(ROOT / task_settings['base_config']))
    config['project']['seed'] = int(matrix['seed'])
    preprocessing = config['preprocessing']
    for operation in ('denoising', 'clahe', 'instaboost'):
        preprocessing.pop(operation, None)
        preprocessing.setdefault('augmentations', {})[operation] = False
    preprocessing.update(copy.deepcopy(matrix['variants'][variant]))
    if task == 'classification' and instaboost_settings(preprocessing)['enabled']:
        raise ValueError('InstaBoost is segmentation-only; synthetic constitution labels are not supported')
    config['runtime'].update(epochs=task_settings['epochs'], batch_size=task_settings['batch_size'],
                             num_workers=0, device='auto', dry_run_only=False)
    config[task]['output_dir'] = str(output)
    return config


def display_tensor(sample: dict, config: dict) -> Image.Image:
    tensor = sample['image'].detach().cpu()
    preprocessing = config['preprocessing']
    if preprocessing.get('normalize', False):
        tensor = tensor * torch.tensor(preprocessing['std'])[:, None, None] + torch.tensor(preprocessing['mean'])[:, None, None]
    array = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array)


def preview(images: list[tuple[str, Image.Image]], destination: Path) -> None:
    canvas = Image.new('RGB', (224 * len(images), 250), 'white')
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(images):
        canvas.paste(ImageOps.contain(image, (224, 224)), (index * 224, 25))
        draw.text((index * 224 + 4, 5), label, fill='black')
    canvas.save(destination)


def finite_values(value) -> bool:
    if isinstance(value, dict):
        return all(finite_values(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_values(item) for item in value)
    return not isinstance(value, (float, int)) or bool(np.isfinite(value))


def audit(config: dict, task: str, output: Path, limit: int | None) -> dict:
    seed = int(config['project']['seed'])
    random.seed(seed)
    torch.manual_seed(seed)
    train, val = build_train_val_datasets(config, ROOT, .1, seed, require_masks=task == 'segmentation')
    processor = ImagePreprocessor(config['preprocessing'])
    counts, statuses = Counter(), Counter()
    rows = []
    previews = []
    started = time.perf_counter()
    for split, dataset in (('train', train), ('val', val)):
        indices = range(len(dataset) if limit is None else min(limit, len(dataset)))
        for index in indices:
            sample = dataset[index]
            expected = tuple(config['preprocessing']['image_size'])
            if tuple(sample['image'].shape) != (3, *expected) or not torch.isfinite(sample['image']).all():
                raise AssertionError(f'Invalid image: {sample["image_id"]}')
            if task == 'segmentation':
                mask = sample['mask']
                if tuple(mask.shape) != (1, *expected) or not set(mask.unique().tolist()) <= {0., 1.} or not mask.any():
                    raise AssertionError(f'Invalid mask: {sample["image_id"]}')
            if split == 'val':
                repeated = dataset[index]
                torch.testing.assert_close(sample['image'], repeated['image'], rtol=0, atol=0)
                if 'instance_augmentation' in sample:
                    raise AssertionError('Validation was augmented')
            status = sample.get('instance_augmentation', {}).get('status', 'disabled')
            statuses[status] += 1
            record = dataset.records[index]
            with Image.open(record.image_path) as handle:
                original = handle.convert('RGB')
            processed = processor(original)
            before, after = np.asarray(original), np.asarray(processed)
            before_lab = cv2.cvtColor(before.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
            after_lab = cv2.cvtColor(after.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
            delta = after_lab - before_lab
            row = {'image_id': record.image_id, 'split': split, 'status': status,
                   'rgb_mae': float(np.abs(after.astype(float) - before).mean()),
                   'mean_delta_e76_from_input': float(np.linalg.norm(delta, axis=2).mean()),
                   'mean_ab_shift_from_input': float(np.linalg.norm(delta[..., 1:], axis=2).mean())}
            rows.append(row)
            if split == 'train' and len(previews) < 3:
                images = [('original', original), ('fixed preprocessing', processed), ('train tensor (RGB)', display_tensor(sample, config))]
                if task == 'segmentation':
                    images.append(('transformed mask', Image.fromarray((sample['mask'][0].numpy() * 255).astype(np.uint8)).convert('RGB')))
                destination = output / f'preview_{len(previews) + 1}.png'
                preview(images, destination)
                previews.append(str(destination))
            counts[split] += 1
        print(json.dumps({'audit_progress': task, 'output': str(output), 'split': split, 'checked': counts[split]}), flush=True)
    with (output / 'per_sample.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = {key: float(np.mean([row[key] for row in rows])) for key in
             ('rgb_mae', 'mean_delta_e76_from_input', 'mean_ab_shift_from_input')}
    return {'status': 'passed', 'counts': dict(counts), 'instance_status_counts': dict(statuses),
            'train_transform': train.transform.describe(), 'val_transform': val.transform.describe(),
            'pixel_change_diagnostics': means, 'diagnostic_note': 'Changes relative to input, not color accuracy or clinical validation; entire image measured.',
            'seconds': time.perf_counter() - started, 'previews': previews,
            'test_evaluated': False, 'limit_per_split': limit}


def smoke(config: dict, task: str, output: Path) -> dict:
    from trainers import ClassificationTrainer, SegmentationTrainer
    random.seed(int(config['project']['seed']))
    torch.manual_seed(int(config['project']['seed']))
    config = copy.deepcopy(config)
    config['runtime'].update(batch_size=2, num_workers=0)
    trainer_type = SegmentationTrainer if task == 'segmentation' else ClassificationTrainer
    trainer = trainer_type(config, project_root=ROOT)
    train_loader, val_loader = trainer._build_dataloaders()
    training = trainer._train_epoch(train_loader, max_batches=1)
    validation = trainer.validate(val_loader, max_batches=1)
    if not finite_values(training) or not finite_values(validation):
        raise AssertionError('Non-finite training or validation metric')
    # One batch only: exercises actual weights/optimizer, not a performance experiment.
    result = {'status': 'passed', 'mode': 'one_batch_smoke', 'device': str(trainer.device),
              'train_dataset_size': len(train_loader.dataset), 'val_dataset_size': len(val_loader.dataset),
              'train': training, 'val': validation, 'test_evaluated': False,
              'formal_training_completed': False, 'checkpoints_saved': False}
    if task == 'classification':
        result['model_info'] = trainer._describe_model()
    else:
        from scripts.predict_masks import build_prediction_records, predict_records
        checkpoint = Path(trainer._save_checkpoint('smoke_checkpoint.pt', 1, {'train': training, 'val': validation}))
        records = build_prediction_records(config, project_root=ROOT, split='val', limit=1)
        predictions = predict_records(config=config, project_root=ROOT, checkpoint_path=checkpoint,
                                      output_dir=output / 'checkpoint_val_preview', records=records)
        for prediction in predictions['predictions']:
            with Image.open(prediction['source_image_path']) as original:
                original_size = original.size
            for artifact in prediction['artifacts'].values():
                with Image.open(artifact) as saved:
                    if saved.size != original_size:
                        raise AssertionError('Checkpoint inference did not restore the original size')
        result.update(checkpoints_saved=True, checkpoint=str(checkpoint),
                      checkpoint_val_prediction='passed', predictions=predictions)
    del trainer, train_loader, val_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, default=ROOT / 'configs/preprocessing_experiments.yaml')
    parser.add_argument('--task', choices=['segmentation', 'classification', 'both'], default='both')
    parser.add_argument('--variants', nargs='+', default=None)
    parser.add_argument('--mode', choices=['audit', 'smoke', 'train'], default='audit')
    parser.add_argument('--limit', type=int, default=None, help='Audit only: samples per split; omit for all train/val')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.mode != 'audit'):
        parser.error('--limit must be positive and is only valid in audit mode')
    matrix = load_project_config(args.matrix)
    tasks = list(matrix['tasks']) if args.task == 'both' else [args.task]
    variants = args.variants or list(matrix['variants'])
    unknown = set(variants) - set(matrix['variants'])
    if unknown:
        parser.error(f'Unknown variants: {sorted(unknown)}')
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    summary = {'mode': args.mode, 'runs': [], 'skipped': [], 'test_evaluated': False,
               'versions': {name: version(name) for name in ('torch', 'torchvision', 'numpy', 'opencv-python-headless')}}
    for task in tasks:
        for variant in variants:
            if task == 'classification' and instaboost_settings(matrix['variants'][variant])['enabled']:
                summary['skipped'].append({'task': task, 'variant': variant, 'reason': 'InstaBoost is segmentation-only'})
                continue
            output = output_root / task / variant
            output.mkdir(parents=True)
            config = effective_config(matrix, task, variant, output)
            (output / 'effective_config.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
            print(json.dumps({'starting': task, 'variant': variant, 'mode': args.mode}), flush=True)
            if args.mode == 'audit':
                result = audit(config, task, output, args.limit)
            elif args.mode == 'smoke':
                result = smoke(config, task, output)
            else:
                from trainers import ClassificationTrainer, SegmentationTrainer
                trainer_type = SegmentationTrainer if task == 'segmentation' else ClassificationTrainer
                trainer = trainer_type(config, project_root=ROOT)
                result = trainer.fit()
                del trainer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            # Revalidate source hashes after processing; transformations never write raw data.
            read_split_manifest(ROOT / config['dataset']['split_manifest'], ROOT)
            result.update(task=task, variant=variant, split_manifest_sha256=split_manifest_digest(config, ROOT),
                          preprocessing_sha256=preprocessing_digest(config))
            (output / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
            summary['runs'].append(result)
            (output_root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
            print(json.dumps({'completed': task, 'variant': variant, 'status': result['status']}), flush=True)
    # The last requested combination may be excluded; persist its reason too.
    (output_root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
