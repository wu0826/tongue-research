"""Sparse expert phenotype labels, frozen independently of constitution data."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .splits import image_hashes, read_split_manifest
from .tongue_dataset import load_project_config
from .transforms import build_basic_transform


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_multilabel_split(labels, validation_ratio, seed):
    """Iterative stratification followed by label-only balancing to an exact sample count."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    labels = np.asarray(labels, dtype=int)
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=validation_ratio, random_state=seed)
    train, val = next(splitter.split(np.zeros((len(labels), 1)), labels))
    train, val = set(train.tolist()), set(val.tolist())
    desired = int(round(len(labels) * validation_ratio))
    target = labels.sum(0) * desired / len(labels)
    denominator = np.maximum(labels.sum(0), 1)
    rng = np.random.RandomState(seed)
    while len(val) != desired:
        adding = len(val) < desired
        origin, destination = (train, val) if adding else (val, train)
        candidates = rng.permutation(sorted(origin))
        current = labels[sorted(val)].sum(0)
        projected = current + (1 if adding else -1) * labels[candidates]
        score = (((projected - target) / denominator) ** 2).sum(1)
        remaining = labels[sorted(origin)].sum(0) - labels[candidates]
        score[(remaining < 1).any(1)] = np.inf
        if not np.isfinite(score).any():
            raise ValueError('Cannot achieve the requested split size while retaining class coverage')
        selected = int(candidates[int(score.argmin())])
        origin.remove(selected)
        destination.add(selected)
    return sorted(train), sorted(val)


def load_feature_registry(config, project_root):
    root = Path(project_root)
    destination = root / config['source']['manifest_dir']
    metadata = json.loads((destination / 'metadata.json').read_text(encoding='utf-8'))
    manual_path = root / config['source']['dataset_dir'] / config['source']['manual_labels']
    if file_digest(manual_path) != metadata['manual_labels_sha256']:
        raise ValueError('Manual phenotype labels changed after the split was frozen')
    if metadata['tasks'] != config['tasks']:
        raise ValueError('Phenotype task definitions changed after split freeze')
    manifest = destination / 'manifest.csv'
    if file_digest(manifest) != metadata['manifest_sha256']:
        raise ValueError('Frozen phenotype manifest changed')
    if metadata.get('full_manifest_sha256'):
        full_path = destination / 'all_manifest.csv'
        if file_digest(full_path) != metadata['full_manifest_sha256']:
            raise ValueError('Full held-out manifest changed')
        audit_path = destination / 'leakage_audit.json'
        if file_digest(audit_path) != metadata['leakage_audit_sha256']:
            raise ValueError('Holdout leakage audit changed')
        all_rows = read_split_manifest(full_path, root)
        by_path = {row['image_path']: row for row in all_rows}
        with manifest.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            if row != by_path.get(row['image_path']):
                raise ValueError('Supervised subset differs from the full holdout registry')
    else:
        rows = read_split_manifest(manifest, root)
    original = load_project_config(root / config['original_config'])
    for key, path in metadata['original_source_files'].items():
        if file_digest(root / path['path']) != path['sha256']:
            raise ValueError(f'Original dataset source changed: {key}')
    return rows, metadata


def prepare_feature_registry(config, project_root):
    root = Path(project_root)
    destination = root / config['source']['manifest_dir']
    if (destination / 'metadata.json').exists():
        rows, metadata = load_feature_registry(config, root)
        return metadata
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Manifest directory already contains an incomplete preparation; choose a new version')
    if config['source'].get('test_ratio'):
        raise ValueError('Use prepare_tonguexpert_holdout.py; a test holdout must not become a two-way split')
    source = root / config['source']['dataset_dir']
    manual_path = source / config['source']['manual_labels']
    with manual_path.open(encoding='utf-8-sig', newline='') as handle:
        manual = list(csv.DictReader(handle, delimiter='\t'))
    if len({row['SID'] for row in manual}) != len(manual):
        raise ValueError('Duplicate manual SID rows')
    original = load_project_config(root / config['original_config'])
    original_sources = {
        'split': original['dataset']['split_manifest'],
        'classification_labels': original['classification']['labels_manifest'],
        'class_map': original['classification']['label_map_file'],
    }
    protected = read_split_manifest(root / original_sources['split'], root)
    protected_pixels = {row['pixel_sha256'] for row in protected}
    records, one_hot, seen = [], [], set()
    for row in sorted(manual, key=lambda item: item['SID']):
        labels, presence = {}, []
        for task, spec in config['tasks'].items():
            value = row[spec['column']]
            if value != config['source']['missing_label'] and value not in spec['classes']:
                raise ValueError(f'Unknown manual label {task}: {value}')
            label = -100 if value == config['source']['missing_label'] else spec['classes'].index(value)
            labels[task] = label
            presence.extend([int(label == index) for index in range(len(spec['classes']))])
        if all(value == -100 for value in labels.values()):
            continue
        image = source / config['source']['raw_dir'] / (row['SID'] + '.jpg')
        mask = source / config['source']['mask_dir'] / (row['SID'] + '.jpg')
        sha, pixel = image_hashes(image)
        if pixel in protected_pixels:
            raise ValueError(f'Cross-dataset image overlap: {row["SID"]}')
        if pixel in seen:
            raise ValueError('Duplicate phenotype images require explicit grouping before split creation')
        seen.add(pixel)
        records.append({'group_id': row['SID'], 'image_path': image.relative_to(root).as_posix(),
                        'mask_path': mask.relative_to(root).as_posix(), 'sha256': sha, 'pixel_sha256': pixel,
                        'mask_sha256': file_digest(mask), 'split': '', **labels})
        one_hot.append(presence)
    train, val = exact_multilabel_split(one_hot, config['source']['validation_ratio'], int(config['seed']))
    for index in train:
        records[index]['split'] = 'train'
    for index in val:
        records[index]['split'] = 'val'
    counts = {}
    for task, spec in config['tasks'].items():
        counts[task] = {}
        for split in ('train', 'val'):
            values = [int(row[task]) for row in records if row['split'] == split]
            counts[task][split] = [values.count(index) for index in range(len(spec['classes']))]
            if not all(counts[task][split]):
                raise ValueError(f'Class absent from {task}/{split}; revise the split before training')
    destination.mkdir(parents=True, exist_ok=True)
    manifest = destination / 'manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {'manual_rows': len(manual), 'samples': len(records), 'train': len(train), 'val': len(val),
                'manual_labels_sha256': file_digest(manual_path), 'manifest_sha256': file_digest(manifest),
                'tasks': config['tasks'], 'counts': counts, 'seed': int(config['seed']),
                'validation_ratio': config['source']['validation_ratio'],
                'split_method': 'iterative_multilabel_stratification_with_exact_size_balance',
                'original_source_files': {key: {'path': value, 'sha256': file_digest(root / value)}
                                          for key, value in original_sources.items()}}
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    load_feature_registry(config, root)
    return metadata


class TransferDataset(Dataset):
    def __init__(self, rows, task_names, preprocessing, project_root, training=False):
        self.rows, self.task_names, self.project_root = rows, list(task_names), Path(project_root)
        self.transform = build_basic_transform({'preprocessing': preprocessing}, training=training, task='classification')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.project_root / row['image_path']) as handle:
            sample = self.transform({'image': handle.convert('RGB'), 'image_id': row['group_id']})
        return {'image': sample['image'],
                'targets': torch.tensor([int(row[task]) for task in self.task_names], dtype=torch.long),
                'image_id': row['group_id']}
