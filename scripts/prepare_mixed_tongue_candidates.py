"""Build a 3000-image candidate cohort with native labels; no label imputation/training."""
from collections import Counter, defaultdict
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.shezhen import select_groups_exact
from datasets.tonguexpert import file_digest


def prepare(root):
    root = Path(root)
    destination = root / 'data/mixed_tongue_3000_v1'
    if destination.exists():
        raise FileExistsError('Candidate cohort is versioned; do not overwrite an existing selection')
    audit_path = root / 'outputs/shezhen_audit/image_registry.csv'
    with audit_path.open(encoding='utf-8-sig') as handle:
        shezhen = list(csv.DictReader(handle))
    groups = defaultdict(list)
    for row in shezhen:
        groups[row['group_id']].append(row)
    cross_split_groups = {group for group, rows in groups.items() if len({row['source_split'] for row in rows}) > 1}
    by_pixel = defaultdict(list)
    for row in shezhen:
        by_pixel[row['pixel_sha256']].append(row)
    conflicting_pixels = {pixel for pixel, rows in by_pixel.items()
                          if len({row['consensus_category_ids'] for row in rows if row['consensus_valid'] == '1'}) > 1}
    eligible, reasons = defaultdict(list), Counter()
    used_pixels = set()
    for row in sorted(shezhen, key=lambda row: (row['source_split'], -int(row['consensus_annotation_count']), row['sample_id'])):
        if row['source_split'] == 'test':
            reasons['source_test_reserved'] += 1
            continue
        if row['group_id'] in cross_split_groups:
            reasons['source_group_crosses_original_splits'] += 1
            continue
        if row['cross_dataset_excluded'] == '1':
            reasons['matches_tonguexpert_or_old_dataset'] += 1
            continue
        if row['consensus_valid'] != '1':
            reasons['annotation_consensus_or_geometry_invalid'] += 1
            continue
        if row['pixel_sha256'] in conflicting_pixels:
            reasons['exact_duplicate_annotations_disagree'] += 1
            continue
        if not json.loads(row['consensus_positive_names']):
            reasons['only_unmapped_categories'] += 1
            continue
        if row['pixel_sha256'] in used_pixels:
            reasons['duplicate_pixel_copy'] += 1
            continue
        used_pixels.add(row['pixel_sha256'])
        eligible[row['source_split']].append(row)
    with (root / 'data/tonguexpert_holdout_v1/manifest.csv').open(encoding='utf-8-sig') as handle:
        tonguexpert = [row for row in csv.DictReader(handle) if row['split'] in ('train', 'val')]
    old_counts = Counter(row['split'] for row in tonguexpert)
    selected = {split: select_groups_exact(eligible[split], target - old_counts[split], 42 + index)
                for index, (split, target) in enumerate([('train', 2700), ('val', 300)])}
    records = []
    for row in tonguexpert:
        records.append({'sample_id': 'tonguexpert:' + row['sid'], 'source_dataset': 'TonguExpertDatabase',
                        'source_task': 'four_categorical_phenotypes', 'split': row['split'],
                        'source_split': row['split'], 'group_id': 'tonguexpert:' + row['group_id'],
                        'image_path': row['image_path'], 'sha256': row['sha256'], 'pixel_sha256': row['pixel_sha256'],
                        **{task: int(row[task]) for task in ('coating_color', 'body_color', 'fissure', 'toothmark')},
                        'native_positive_names': '[]', 'yolo_annotation_path': '', 'yolo_sha256': '',
                        'xml_annotation_path': '', 'xml_sha256': '', 'source_annotation_status': 'manual_L1_known_at_least_one'})
    for split, rows in selected.items():
        for row in rows:
            records.append({'sample_id': row['sample_id'], 'source_dataset': 'shezhen_datasets1',
                            'source_task': 'native_detection_auxiliary', 'split': split,
                            'source_split': row['source_split'], 'group_id': 'shezhen:' + row['group_id'],
                            'image_path': row['image_path'], 'sha256': row['sha256'], 'pixel_sha256': row['pixel_sha256'],
                            **dict.fromkeys(('coating_color', 'body_color', 'fissure', 'toothmark'), -100),
                            'native_positive_names': row['consensus_positive_names'],
                            **{key: row[key] for key in ('yolo_annotation_path', 'yolo_sha256', 'xml_annotation_path', 'xml_sha256')},
                            'source_annotation_status': 'release_declared_manual_voc_yolo_consensus'})
    for name in ('sample_id', 'image_path', 'pixel_sha256'):
        if len({row[name] for row in records}) != 3000:
            raise AssertionError(f'Duplicated or incomplete candidate {name}')
    for field in ('group_id', 'sha256', 'pixel_sha256'):
        if {row[field] for row in records if row['split'] == 'train'} & {row[field] for row in records if row['split'] == 'val'}:
            raise AssertionError('Cross-split candidate leakage')
    destination.mkdir(parents=True)
    with (destination / 'candidate_manifest.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    metadata = {'status': 'candidate_selection_complete_training_requires_task_adapter', 'training_enabled': False,
                'training_started': False, 'image_count': len(records), 'split_counts': dict(Counter(row['split'] for row in records)),
                'source_counts': dict(Counter(row['source_dataset'] + '/' + row['split'] for row in records)),
                'eligible_shezhen': {split: len(rows) for split, rows in eligible.items()}, 'exclusions': dict(reasons),
                'manifest_sha256': file_digest(destination / 'candidate_manifest.csv'),
                'shezhen_registry_sha256': file_digest(audit_path),
                'tonguexpert_parent_sha256': file_digest(root / 'data/tonguexpert_holdout_v1/all_manifest.csv'),
                'tonguexpert_test_retained': 599, 'shezhen_published_test_retained': 553,
                'native_task_compatibility': 'Shared encoder with separate detection/classification tasks; not a drop-in four-head supervised dataset',
                'four_head_supervised_images': len(tonguexpert), 'new_source_unknown_four_head_labels': 1573,
                'source_category_policy': 'Keep positive native IDs 0..17, retain original files; IDs18..20 conflict and ID21 is invalid; unlisted features unknown',
                'subject_identity_verified': False}
    (destination / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False))
    return metadata


if __name__ == '__main__':
    prepare(ROOT)
