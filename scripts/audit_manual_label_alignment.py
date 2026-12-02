"""Reconcile source manual label rows against the historical release filenames."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def audit(config_path, historical_report):
    config = yaml.safe_load(config_path.read_bytes())
    settings, tasks = config['source'], config['tasks']
    source = ROOT / settings['dataset_dir']
    manual = source / settings['manual_labels']
    manual_sha = hashlib.sha256(manual.read_bytes()).hexdigest()
    archived = json.loads(historical_report.read_bytes())['audit']
    if manual_sha != archived['manual_label_sha256']:
        raise ValueError('The source manual table is not the release used in the archived study')
    with manual.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    identifiers = Counter(row['SID'] for row in rows)
    raw_paths = list((source / settings['raw_dir']).glob('*.jpg'))
    mask_paths = list((source / settings['mask_dir']).glob('*.jpg'))
    image_ids, mask_ids = ({path.stem for path in paths} for paths in (raw_paths, mask_paths))
    images = image_ids & mask_ids
    missing = settings['missing_label']
    duplicates = sum(count > 1 for count in identifiers.values())
    missing_image = sum(row['SID'] not in image_ids for row in rows)
    missing_mask = sum(row['SID'] not in mask_ids for row in rows)
    matched_rows = sum(row['SID'] in images for row in rows)
    if duplicates or missing_image or missing_mask:
        raise ValueError('Duplicate manual SIDs or unmatched label rows violate the historical intake rules')
    if len(image_ids) != len(raw_paths) or len(mask_ids) != len(mask_paths):
        raise ValueError('Duplicate image or mask filenames')

    per_task = {task: Counter(row[spec['column']] for row in rows) for task, spec in tasks.items()}
    for task, spec in tasks.items():
        if set(per_task[task]) - {missing, *spec['classes']}:
            raise ValueError(f'Unexpected label values in {task}')
    counts = Counter(sum(row[spec['column']] in spec['classes'] for spec in tasks.values()) for row in rows)
    observed_images = len(rows) - counts[0]
    if (len(rows), len(images), observed_images, counts[len(tasks)]) != (
            archived['manual_table_rows'], archived['image_mask_pairs'],
            archived['images_with_any_manual_label'], archived['images_with_all_manual_labels']):
        raise ValueError('Alignment counts disagree with the historical study audit')
    for task, spec in tasks.items():
        observed = {label: per_task[task][label] for label in spec['classes']}
        if observed != archived['manual_class_counts'][task]:
            raise ValueError(f'Class counts disagree with the historical study audit: {task}')

    return {
        'manual_label_sha256': manual_sha, 'historical_audit_report_sha256': hashlib.sha256(historical_report.read_bytes()).hexdigest(),
        'source_rows': len(rows), 'distinct_manual_sids': len(identifiers), 'matched_rows': matched_rows,
        'duplicate_manual_sids': duplicates, 'unmatched_to_raw_rows': missing_image, 'unmatched_to_mask_rows': missing_mask,
        'released_image_mask_pairs': len(images), 'matched_all_unknown_rows': counts[0],
        'released_pairs_without_manual_row': len(images - identifiers.keys()), 'observed_images': observed_images,
        'counts_by_observed_field_total': {i: counts[i] for i in range(len(tasks) + 1)},
        'per_task_manual_rows': {task: dict(values) for task, values in per_task.items()},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tongue_features.yaml')
    parser.add_argument('--historical-report', type=Path,
                        default=ROOT / 'outputs/segmentation_rsi_baseline_check/development_methods.json')
    args = parser.parse_args()
    print(json.dumps(audit(args.config, args.historical_report), indent=2))
