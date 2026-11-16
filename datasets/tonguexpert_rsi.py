"""TonguExpert-only frozen development data and group-preserving inner folds."""
import copy
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import yaml

from .splits import image_hashes
from .tonguexpert import file_digest
from .transforms import build_basic_transform


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    for attempt in range(21):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 20:
                raise
            time.sleep(.05)


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_config(path, root):
    root = Path(root)
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    baseline = yaml.safe_load((root / config['baseline_config']).read_text(encoding='utf-8'))
    if config['scope'] != 'tonguexpert_rsi' or config['source'] != 'TonguExpertDatabase':
        raise ValueError('RSI is restricted to TonguExpert')
    if not config['training_enabled'] or config['training']['epochs'] != 100 or config['training']['batch_size'] != 8:
        raise ValueError('Expected enabled 100-epoch physical-batch8 protocol')
    if config['selection']['primary'] != 'mean_task_accuracy' or config['selection']['epoch'] != 100:
        raise ValueError('Primary metric / terminal budget cannot change')
    if config['test']['selection_uses_test'] or config['test']['seed'] != 42:
        raise ValueError('Test selection or cherry-picking a seed is forbidden')
    return config, baseline


def source_records(config, baseline, root, test=False):
    root = Path(root)
    directory = root / baseline['source']['manifest_dir']
    metadata = read_json(directory / 'metadata.json')
    for name, key in [('manifest.csv', 'manifest_sha256'), ('all_manifest.csv', 'full_manifest_sha256'),
                      ('leakage_audit.json', 'leakage_audit_sha256')]:
        if file_digest(directory / name) != metadata[key]:
            raise ValueError('Frozen holdout provenance changed: ' + name)
    manual = root / baseline['source']['dataset_dir'] / baseline['source']['manual_labels']
    if file_digest(manual) != metadata['manual_labels_sha256'] or metadata['tasks'] != baseline['tasks']:
        raise ValueError('Manual labels or task semantics changed')
    audit = read_json(directory / 'leakage_audit.json')
    if audit['cross_split_near_candidate_count'] or any(
            count for intersections in audit['cross_split_intersections'].values() for count in intersections.values()):
        raise ValueError('Published holdout has known leakage')
    # No test images are opened here. The test caller must first freeze final_selection.json.
    with (directory / 'manifest.csv').open(encoding='utf-8-sig', newline='') as handle:
        selected = [row for row in csv.DictReader(handle)
                    if (row['split'] == 'test') == test]
    if test:
        return [{**row, 'sample_id': 'tonguexpert:' + row['sid']} for row in selected], metadata
    cohort = csv_rows(root / config['cohort_manifest'])
    cohort_meta = read_json(root / config['cohort_metadata'])
    if file_digest(root / config['cohort_manifest']) != cohort_meta['manifest_sha256']['TonguExpertDatabase']:
        raise ValueError('Frozen labelled development cohort changed')
    originals = {row['image_path']: row for row in selected}
    rows = []
    for item in cohort:
        if item['source_dataset'] != 'TonguExpertDatabase' or item['split'] not in ('train', 'val'):
            raise ValueError('Another source or test row entered development')
        original = originals[item['image_path']]
        for key in ['split', 'sha256', 'pixel_sha256', *baseline['tasks']]:
            if item[key] != original[key]:
                raise ValueError('Cohort does not match held-out registry: ' + key)
        rows.append({**original, 'sample_id': item['sample_id']})
    if Counter(row['split'] for row in rows) != Counter({k: config['expected_counts'][k] for k in ('train', 'val')}):
        raise ValueError('Development counts differ from prespecified cohort')
    return rows, metadata


def assert_disjoint(train, val):
    for key in ('sample_id', 'image_path', 'sha256', 'pixel_sha256', 'group_id'):
        if {r[key] for r in train} & {r[key] for r in val}:
            raise ValueError('Known leakage for ' + key)
    if len({r['sample_id'] for r in train + val}) != len(train + val):
        raise ValueError('Repeated sample')


def class_counts(rows, tasks):
    return {task: [sum(int(row[task]) == i for row in rows) for i in range(len(spec['classes']))]
            for task, spec in tasks.items()}


def grouped_folds(rows, tasks, n_splits, seed):
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    groups = defaultdict(list)
    for row in rows:
        groups[row['group_id']].append(row)
    names = sorted(groups)
    labels = []
    for name in names:
        vector = []
        for task, spec in tasks.items():
            vector.extend(int(any(int(r[task]) == i for r in groups[name])) for i in range(len(spec['classes'])))
            vector.append(int(any(int(r[task]) < 0 for r in groups[name])))
        labels.append(vector)
    splitter = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    assignments = {}
    for fold, (_, indices) in enumerate(splitter.split(np.zeros((len(names), 1)), np.asarray(labels))):
        for index in indices:
            assignments[names[index]] = fold
    result = [{**row, 'fold': assignments[row['group_id']]} for row in rows]
    for fold in range(n_splits):
        train = [r for r in result if r['fold'] != fold]
        val = [r for r in result if r['fold'] == fold]
        assert_disjoint(train, val)
        if any(not all(values) for part in (train, val) for values in class_counts(part, tasks).values()):
            raise ValueError('A fold lacks known class coverage; revise label-only allocation before freezing')
    return result


def prepare_data(config, baseline, root, verify_images=False):
    root = Path(root)
    rows, metadata = source_records(config, baseline, root)
    train, val = ([r for r in rows if r['split'] == split] for split in ('train', 'val'))
    assert_disjoint(train, val)
    if verify_images:
        for row in rows:
            if image_hashes(root / row['image_path']) != (row['sha256'], row['pixel_sha256']):
                raise ValueError('Development image contents changed')
    directory = root / config['data_dir']
    path = directory / 'folds.csv'
    expected = grouped_folds(train, baseline['tasks'], config['folds'], config['seed'])
    if path.exists():
        frozen = csv_rows(path)
        if digest(frozen) != digest([{k: str(v) for k, v in r.items()} for r in expected]):
            raise ValueError('Frozen train folds changed')
    else:
        write_csv(path, expected)
    info = {'source': config['source'], 'train': len(train), 'val': len(val), 'folds_sha256': file_digest(path),
            'cohort_sha256': file_digest(root / config['cohort_manifest']),
            'manual_sha256': metadata['manual_labels_sha256'], 'holdout_sha256': metadata['manifest_sha256'],
            'train_counts': class_counts(train, baseline['tasks']), 'val_counts': class_counts(val, baseline['tasks']),
            'folds': [{'fold': i, 'train': sum(r['fold'] != i for r in expected),
                       'val': sum(r['fold'] == i for r in expected),
                       'train_counts': class_counts([r for r in expected if r['fold'] != i], baseline['tasks']),
                       'val_counts': class_counts([r for r in expected if r['fold'] == i], baseline['tasks'])}
                      for i in range(config['folds'])], 'test_images_opened': False,
            'patient_independence_verified': False}
    if verify_images:
        atomic_json(directory / 'audit.json', {**info, 'image_contents_verified': len(rows),
                    'verified_at': datetime.now(timezone.utc).isoformat()})
    return rows, expected, info


class RSIDataset(Dataset):
    def __init__(self, rows, tasks, preprocessing, root, training=False):
        self.rows, self.tasks, self.root = rows, list(tasks), Path(root)
        self.transform = build_basic_transform({'preprocessing': copy.deepcopy(preprocessing)}, training=training, task='classification')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row['image_path']) as handle:
            sample = self.transform({'image': handle.convert('RGB'), 'image_id': row['sample_id']})
        return {'image': sample['image'], 'targets': torch.tensor([int(row[t]) for t in self.tasks]),
                'image_id': row['sample_id']}
