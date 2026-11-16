"""Frozen mixed-source data with native objects kept separate from phenotype labels."""
import copy
import csv
import json
import random
from collections import Counter
from pathlib import Path

import torch
import yaml
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from .shezhen import read_yolo, valid_bbox
from .tonguexpert import file_digest, load_feature_registry
from .transforms import build_basic_transform

TONGUEXPERT = 'TonguExpertDatabase'
SHEZHEN = 'shezhen_datasets1'


def load_mixed_config(path, root):
    root = Path(root)
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    baseline = yaml.safe_load((root / config['baseline_config']).read_text(encoding='utf-8'))
    policy = yaml.safe_load((root / config['annotation_policy']).read_text(encoding='utf-8'))
    if config['scope'] != 'mixed_tongue_candidate':
        raise ValueError('Expected a mixed-source configuration')
    if config['adapter']['kind'] != 'pooled_feature_positive_set_auxiliary':
        raise ValueError('Unsupported mixed-source adapter kind')
    if policy.get('native_namespace') != 'yolo_txt' or config['label_policy'].get('namespace') != 'yolo_txt':
        raise ValueError('Native detection labels require the source-specific YOLO namespace')
    source_dictionary = yaml.safe_load((root / policy['native_dictionary']).read_text(encoding='utf-8'))
    if policy['native_classes'] != source_dictionary['names'] or len(policy['native_classes']) != source_dictionary['nc']:
        raise ValueError('Native category names must match the YOLO YAML, not the COCO dictionary')
    if (policy['missing_value'] != -100 or policy['unlisted_class'] != 'unknown' or
            policy['presence_to_severity_mapping'] or policy['unmatched_prediction_supervision'] != 'ignore' or
            any(value is not None for value in policy['cross_source_mapping'].values())):
        raise ValueError('Unsupported cross-source label policy; preserve unknowns and native tasks')
    if sorted(policy['native_classes']) != config['label_policy']['safe_native_category_ids']:
        raise ValueError('Native category whitelist differs from reviewed configuration')
    if (set(policy['native_classes']) & set(policy['ignored_native_ids']) or
            set(policy['native_classes']) & set(policy['invalid_native_ids'])):
        raise ValueError('Native category policy sets overlap')
    if (config['label_policy']['missing'] != -100 or config['label_policy']['unlisted_detection_class'] != 'unknown' or
            config['label_policy']['do_not_map_presence_to_severity'] is not True):
        raise ValueError('Mixed configuration must preserve unknown labels and severity semantics')
    return config, baseline, policy


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def load_mixed_registry(config, baseline, root):
    """Verify frozen provenance before exposing train/val; never expose test here."""
    root = Path(root)
    directory = root / config['manifest_dir']
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    manifest = directory / config['manifest']
    if file_digest(manifest) != metadata['manifest_sha256']:
        raise ValueError('Frozen mixed manifest changed')
    if file_digest(root / config['shezhen_registry']) != metadata['shezhen_registry_sha256']:
        raise ValueError('Source audit registry changed')
    if file_digest(root / config['tonguexpert_parent']) != metadata['tonguexpert_parent_sha256']:
        raise ValueError('TonguExpert frozen parent changed')
    te_rows, _ = load_feature_registry(baseline, root)
    expected = {row['image_path']: row for row in te_rows if row['split'] in {'train', 'val'}}
    source = {row['sample_id']: row for row in read_csv(root / config['shezhen_registry'])}
    rows = read_csv(manifest)
    feature_path = root / config['source_feature_manifest']
    feature_metadata = json.loads(feature_path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
    if (feature_metadata['cohort_manifest_sha256'] != metadata['manifest_sha256'] or
            file_digest(feature_path) != feature_metadata['manifest_sha256']):
        raise ValueError('Native feature manifest differs from the frozen cohort/version')
    if feature_metadata['native_classes'] != {str(key): value for key, value in yaml.safe_load(
            (root / config['annotation_policy']).read_text(encoding='utf-8'))['native_classes'].items()}:
        raise ValueError('Native feature vocabulary differs from source policy')
    native_features = {row['sample_id']: row for row in read_csv(feature_path)}
    if Counter(row['split'] for row in rows) != Counter(train=int(config['target_train_images']), val=int(config['target_val_images'])):
        raise ValueError('Configured candidate image counts differ from the frozen manifest')
    tasks = list(baseline['tasks'])
    for row in rows:
        if row['split'] not in {'train', 'val'}:
            raise ValueError('Reserved test is not available through the mixed loader')
        if row['source_dataset'] == TONGUEXPERT:
            original = expected.get(row['image_path'])
            if original is None or original['split'] != row['split'] or any(row[key] != original[key] for key in tasks):
                raise ValueError('TonguExpert targets/split differ from frozen manual labels')
        elif row['source_dataset'] == SHEZHEN:
            original = source[row['sample_id']]
            feature = native_features.get(row['sample_id'])
            if feature is None or feature['split'] != row['split'] or feature['annotation_path'] != row['yolo_annotation_path']:
                raise ValueError('Missing or inconsistent native feature labels')
            if original['consensus_valid'] != '1' or original['cross_dataset_excluded'] != '0':
                raise ValueError('Source row did not pass the annotation/leakage audit')
            if row['split'] != original['source_split'] or any(int(row[key]) != -100 for key in tasks):
                raise ValueError('Cross-source labels or source split changed')
            for kind in ('yolo', 'xml'):
                if row[f'{kind}_annotation_path'] != original[f'{kind}_annotation_path'] or row[f'{kind}_sha256'] != original[f'{kind}_sha256']:
                    raise ValueError('Native annotation provenance differs from source audit')
                if file_digest(root / row[f'{kind}_annotation_path']) != row[f'{kind}_sha256']:
                    raise ValueError('Native manual annotation changed')
        else:
            raise ValueError('Unknown source dataset')
    return rows, metadata


class BoxTransform:
    """Horizontal flip and exact letterbox geometry; unsupported rotation fails closed."""
    def __init__(self, config, training=False, flip_probability=None):
        self.config = copy.deepcopy(config)
        augmentations = config.get('augmentations', {})
        if float(augmentations.get('rotation_degrees', 0)) != 0:
            raise ValueError('Mixed bbox rotation is not implemented; use rotation_degrees: 0')
        unsupported = set(augmentations) - {'flip', 'rotation_degrees', 'rotation_expand'}
        if unsupported:
            raise ValueError(f'Unsupported mixed bbox augmentation: {sorted(unsupported)}')
        self.training = training
        self.flip_probability = (.5 if augmentations.get('flip') else 0.) if flip_probability is None else flip_probability
        if not 0 <= self.flip_probability <= 1:
            raise ValueError('flip_probability must be in [0, 1]')
        # Geometry is applied here; the baseline transform handles deterministic resize/normalization.
        self.transform = build_basic_transform({'preprocessing': config}, training=False, task='classification')

    def __call__(self, image, boxes):
        boxes = boxes.clone().float().reshape(-1, 4)
        width, height = image.size
        if self.training and random.random() < self.flip_probability:
            image = ImageOps.mirror(image)
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        sample = self.transform({'image': image})
        spatial = sample['spatial']
        new_height, new_width = spatial['resized_size']
        left, top, _, _ = spatial['padding']
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * new_width / width + left
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * new_height / height + top
        output_height, output_width = sample['image'].shape[-2:]
        boxes /= boxes.new_tensor([output_width, output_height, output_width, output_height])
        return sample['image'], boxes


class MixedTongueDataset(Dataset):
    def __init__(self, rows, task_names, preprocessing, root, native_classes, ignored_ids, num_queries, training=False):
        self.rows, self.task_names, self.root = rows, list(task_names), Path(root)
        self.native_id_to_index = {native_id: index for index, native_id in enumerate(sorted(native_classes))}
        self.ignored_ids, self.num_queries = set(ignored_ids), int(num_queries)
        self.transform = BoxTransform(preprocessing, training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        labels, boxes = [], []
        if row['split'] not in {'train', 'val'}:
            raise ValueError('Reserved test is not available through the mixed loader')
        targets = torch.tensor([int(row[task]) for task in self.task_names], dtype=torch.long)
        with Image.open(self.root / row['image_path']) as handle:
            image = handle.convert('RGB')
        if row['source_dataset'] == SHEZHEN:
            if (targets != -100).any():
                raise ValueError('Cross-source phenotype label imputation is forbidden')
            for category, box in read_yolo(self.root / row['yolo_annotation_path'], *image.size):
                if category in self.ignored_ids:
                    continue
                if category not in self.native_id_to_index:
                    raise ValueError(f'Invalid native category: {category}')
                if not valid_bbox(box, *image.size):
                    raise ValueError('Invalid native bounding box')
                x, y, w, h = box
                clipped = [max(0., x), max(0., y), min(float(image.width), x + w), min(float(image.height), y + h)]
                if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                    raise ValueError('Native bounding box became empty after clipping')
                boxes.append(clipped)
                labels.append(self.native_id_to_index[category])
            if not labels or len(labels) > self.num_queries:
                raise ValueError('Native targets empty or exceed auxiliary queries; never truncate manual labels')
        elif row['source_dataset'] != TONGUEXPERT:
            raise ValueError('Unknown source dataset')
        image, boxes = self.transform(image, torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4))
        return {'image': image, 'targets': targets, 'objects': {'labels': torch.tensor(labels, dtype=torch.long), 'boxes': boxes},
                'source_dataset': row['source_dataset'], 'image_id': row['sample_id']}


def mixed_collate(samples):
    return {'image': torch.stack([item['image'] for item in samples]),
            'targets': torch.stack([item['targets'] for item in samples]),
            **{key: [item[key] for item in samples] for key in ('objects', 'source_dataset', 'image_id')}}
