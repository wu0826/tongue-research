"""Freeze a new full-dataset holdout, retaining sparse manual labels and exposure history."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.holdout import UnionFind, grouped_three_way_split, near_pairs, perceptual_hashes
from datasets.splits import image_hashes, read_split_manifest
from datasets.tonguexpert import file_digest, load_feature_registry


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scan_source(config, root):
    """Read the released data and compute image groups without writing a manifest."""
    settings = config['source']
    source = root / settings['dataset_dir']
    manual_path = source / settings['manual_labels']
    with manual_path.open(encoding='utf-8-sig') as handle:
        manual_rows = list(csv.DictReader(handle, delimiter='\t'))
    if len({row['SID'] for row in manual_rows}) != len(manual_rows):
        raise ValueError('Duplicate manual SID')
    manual = {row['SID']: row for row in manual_rows}
    image_paths = sorted((source / settings['raw_dir']).glob('*.jpg'))
    if len({path.stem for path in image_paths}) != len(image_paths):
        raise ValueError('Duplicate raw image SID')
    if set(manual) - {path.stem for path in image_paths}:
        raise ValueError('Manual labels have missing raw images')
    records, hashes, roi_hashes, one_hot, known = [], [], [], [], []
    for path in image_paths:
        sid = path.stem
        mask_path = source / settings['mask_dir'] / path.name
        sha, pixel = image_hashes(path)
        with Image.open(path) as handle, Image.open(mask_path) as mask:
            rgb = handle.convert('RGB')
            if rgb.size != mask.size:
                raise ValueError(f'Image/mask mismatch: {sid}')
            bounds = mask.convert('L').point(lambda value: 255 if value >= 128 else 0).getbbox()
            if bounds is None:
                raise ValueError(f'Empty tongue mask: {sid}')
            hashes.append(perceptual_hashes(rgb))
            roi_hashes.append(perceptual_hashes(rgb.crop(bounds)))
        labels, indicator = {}, []
        for task, specification in config['tasks'].items():
            value = manual.get(sid, {}).get(specification['column'], settings['missing_label'])
            if value != settings['missing_label'] and value not in specification['classes']:
                raise ValueError(f'Unknown manual class: {task}/{value}')
            label = -100 if value == settings['missing_label'] else specification['classes'].index(value)
            labels[task] = label
            indicator.extend(int(label == index) for index in range(len(specification['classes'])))
        records.append({'group_id': sid, 'sid': sid, 'image_path': path.relative_to(root).as_posix(),
                        'mask_path': mask_path.relative_to(root).as_posix(), 'split': '', 'sha256': sha,
                        'pixel_sha256': pixel, 'mask_sha256': file_digest(mask_path),
                        'phash': f'{hashes[-1][0]:016x}', 'dhash': f'{hashes[-1][1]:016x}', **labels})
        one_hot.append(indicator)
        known.append(any(value >= 0 for value in labels.values()))
    union = UnionFind(len(records))
    pairs, exact, observed = [], [], {}
    for index, row in enumerate(records):
        for key in (row['sha256'], row['pixel_sha256']):
            if key in observed:
                previous = observed[key]
                union.union(previous, index)
                exact.append({'left': records[previous]['sid'], 'right': row['sid']})
            observed[key] = index
    for label, values, threshold in [('full', hashes, settings['near_hash_threshold']),
                                      ('tongue_bbox', roi_hashes, settings['roi_hash_threshold'])]:
        for left, right, phash, dhash in near_pairs(values, threshold=threshold):
            union.union(left, right)
            pairs.append({'left': records[left]['sid'], 'right': records[right]['sid'],
                          'view': label, 'phash_distance': phash, 'dhash_distance': dhash})
    group_ids = [records[union.find(index)]['sid'] for index in range(len(records))]
    total, count_known = len(records), sum(known)
    test_count = round(total * settings['test_ratio'])
    test_known = round(count_known * settings['test_ratio'])
    val_count = round((total - test_count) * settings['validation_ratio'])
    val_known = round((count_known - test_known) * settings['validation_ratio'])
    assignments = grouped_three_way_split(group_ids, one_hot, known, test_count, val_count, test_known, val_known, config['seed'])
    for index, row in enumerate(records):
        row.update(group_id=group_ids[index], split=assignments[index])
    return records, known, hashes, pairs, exact, len(manual_rows)


def prepare(config, root):
    root = Path(root)
    settings = config['source']
    destination = root / settings['manifest_dir']
    if (destination / 'metadata.json').exists():
        _, metadata = load_feature_registry(config, root)
        return metadata
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Incomplete holdout directory; choose a new version rather than overwrite it')
    records, known, hashes, pairs, exact, manual_count = scan_source(config, root)
    assignments = [row['split'] for row in records]
    group_ids = [row['group_id'] for row in records]
    total = len(records)
    manual_path = root / settings['dataset_dir'] / settings['manual_labels']
    original = yaml.safe_load((root / config['original_config']).read_text(encoding='utf-8'))
    original_sources = {'split': original['dataset']['split_manifest'],
                        'classification_labels': original['classification']['labels_manifest'],
                        'class_map': original['classification']['label_map_file']}
    other = read_split_manifest(root / original_sources['split'], root)
    other_hashes = []
    for row in other:
        with Image.open(root / row['image_path']) as handle:
            other_hashes.append(perceptual_hashes(handle.convert('RGB')))
    cross_near = [{'tonguexpert_sid': records[left]['sid'], 'other_image_path': other[right]['image_path'],
                   'phash_distance': phash, 'dhash_distance': dhash}
                  for left, right, phash, dhash in near_pairs(hashes, other_hashes, settings['near_hash_threshold'])]
    other_pixels = {row['pixel_sha256'] for row in other}
    cross_exact = [row['sid'] for row in records if row['pixel_sha256'] in other_pixels]
    if cross_exact:
        raise ValueError('Exact overlap with the original dataset requires a joint holdout before freezing')
    old_manifest = root / settings['previous_manifest']
    with old_manifest.open(encoding='utf-8-sig') as handle:
        previous = {row['group_id']: row['split'] for row in csv.DictReader(handle)}
    exposure = Counter(previous.get(row['sid'], 'not_in_previous_supervised_split')
                       for row in records if row['split'] == 'test')
    group_sets, file_sets, pixel_sets = {}, {}, {}
    for split in ('train', 'val', 'test'):
        selected = [row for row in records if row['split'] == split]
        group_sets[split] = {row['group_id'] for row in selected}
        file_sets[split] = {row['sha256'] for row in selected}
        pixel_sets[split] = {row['pixel_sha256'] for row in selected}
    intersections = {kind: {f'{left}/{right}': len(values[left] & values[right])
                           for left, right in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
                     for kind, values in [('group', group_sets), ('file_sha256', file_sets), ('pixel_sha256', pixel_sets)]}
    if any(count for values in intersections.values() for count in values.values()):
        raise AssertionError('Cross-split leakage detected')
    by_sid = {row['sid']: row for row in records}
    cross_near_count = sum(by_sid[pair['left']]['split'] != by_sid[pair['right']]['split'] for pair in pairs)
    if cross_near_count:
        raise AssertionError('Detected near-duplicate candidates crossed splits')
    labelled = [row for row, active in zip(records, known) if active]
    counts = {task: {split: [sum(row['split'] == split and row[task] == index for row in labelled)
                            for index in range(len(specification['classes']))] for split in ('train', 'val', 'test')}
              for task, specification in config['tasks'].items()}
    if any(not all(values) for task in counts.values() for values in task.values()):
        raise ValueError('At least one class is absent from a split')
    audit = {'total_images': total, 'manual_labelled_images': len(labelled),
             'all_split_counts': dict(Counter(assignments)),
             'labelled_split_counts': dict(Counter(row['split'] for row in labelled)),
             'cross_split_intersections': intersections, 'near_candidates': pairs,
             'cross_split_near_candidate_count': cross_near_count, 'exact_duplicate_pairs': exact,
             'group_count': len(set(group_ids)), 'largest_group': max(Counter(group_ids).values()),
             'other_dataset_registry_images': len(other), 'cross_dataset_exact_images': cross_exact,
             'cross_dataset_near_candidates_full_image_only': cross_near,
             'new_test_previous_exposure': dict(exposure),
             'historical_checkpoint_test_evaluation_allowed': False,
             'subject_identity_verified': False,
             'subject_limitation': 'SID means Sample ID; official release describes 5992 individuals, but no local patient mapping is supplied',
             'near_duplicate_limitation': 'All candidates within the fixed hash thresholds are grouped; this does not prove absence of every possible derivative',
             'training_started': False}
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / 'all_manifest.csv', records)
    write_csv(destination / 'manifest.csv', labelled)
    (destination / 'leakage_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    metadata = {'manual_rows': manual_count, 'samples': len(labelled), 'train': sum(row['split'] == 'train' for row in labelled),
                'val': sum(row['split'] == 'val' for row in labelled), 'test': sum(row['split'] == 'test' for row in labelled),
                'full_samples': total, 'all_split_counts': audit['all_split_counts'],
                'manual_labels_sha256': file_digest(manual_path), 'manifest_sha256': file_digest(destination / 'manifest.csv'),
                'full_manifest_sha256': file_digest(destination / 'all_manifest.csv'),
                'leakage_audit_sha256': file_digest(destination / 'leakage_audit.json'),
                'tasks': config['tasks'], 'counts': counts, 'seed': config['seed'],
                'test_ratio': settings['test_ratio'], 'validation_ratio': settings['validation_ratio'],
                'split_method': 'perceptual_image_groups_iterative_multilabel_exact_count_singleton_balance',
                'previous_manifest_sha256': file_digest(old_manifest),
                'original_source_files': {key: {'path': path, 'sha256': file_digest(root / path)} for key, path in original_sources.items()},
                'training_started': False, 'requires_new_checkpoint': True, 'subject_identity_verified': False}
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    load_feature_registry(config, root)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tongue_features_holdout.yaml')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    print(json.dumps(prepare(config, ROOT), ensure_ascii=False))


if __name__ == '__main__':
    main()
