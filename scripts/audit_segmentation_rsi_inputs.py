"""Audit TonguExpert manual labels and recover checkpoint exposure without writing files."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.tonguexpert import file_digest
from datasets.tonguexpert_rsi import digest
from scripts.prepare_tonguexpert_holdout import scan_source

MANUAL_LABEL_SHA256 = 'fafd2105655a505c1003a89671e488b74acdc139becb77f4c77c7debd58a7b34'


def recover_source(root, config):
    settings = config['source']
    label_path = root / settings['dataset_dir'] / settings['manual_labels']
    label_sha = file_digest(label_path)
    if label_sha != MANUAL_LABEL_SHA256:
        raise ValueError('Manual label file differs from the reviewed TonguExpert release')

    manifest = json.loads((root / 'checkpoints/manifest.json').read_text(encoding='utf-8'))
    models = [item['model'] for item in manifest['checkpoints']]
    if len(set(models)) != len(models) or set(models) != set(config['models']):
        raise ValueError('Checkpoint manifest differs from the configured model set')

    records, known, _, near_pairs, exact_pairs, manual_count = scan_source(config, root)
    splits = defaultdict(list)
    labelled = defaultdict(list)
    for row, has_manual_label in zip(records, known, strict=True):
        splits[row['split']].append(row)
        if has_manual_label:
            labelled[row['split']].append(row)

    for key in ('sid', 'group_id', 'sha256', 'pixel_sha256'):
        seen = set()
        for rows in splits.values():
            values = {row[key] for row in rows}
            if seen & values:
                raise ValueError(f'Historical splits overlap on {key}')
            seen.update(values)

    expected = {
        split: digest(sorted('tonguexpert:' + row['sid'] for row in labelled[split]))
        for split in ('train', 'val')
    }
    checkpoint_matches = {}
    for item in manifest['checkpoints']:
        path = root / item['file']
        if file_digest(path) != item['sha256']:
            raise ValueError(f"Checkpoint SHA256 mismatch: {item['model']}")
        state = torch.load(path, map_location='cpu', weights_only=True)
        match = {
            split: state['pairing'][split + '_ids'] == fingerprint
            and state[split + '_samples'] == len(labelled[split])
            for split, fingerprint in expected.items()
        }
        checkpoint_matches[item['model']] = match
        if not all(match.values()):
            raise ValueError(f"Unverified historical exposure: {item['model']}")

    return splits, labelled, {
        'manual_label_sha256': label_sha,
        'image_mask_pairs': len(records),
        'manual_table_rows': manual_count,
        'images_with_any_manual_label': sum(known),
        'images_with_all_manual_labels': sum(
            all(row[task] >= 0 for task in config['tasks']) for row in records
        ),
        'manual_class_counts': {
            task: dict(
                Counter(spec['classes'][row[task]] for row in records if row[task] >= 0)
            )
            for task, spec in config['tasks'].items()
        },
        'historical_counts': {
            split: {'images': len(rows), 'manually_labelled': len(labelled[split])}
            for split, rows in splits.items()
        },
        'image_groups': len({row['group_id'] for row in records}),
        'near_candidate_pairs': len(near_pairs),
        'exact_duplicate_pairs': len(exact_pairs),
        'historical_test_membership_sha256': digest(
            sorted((row['sid'], row['sha256'], row['pixel_sha256']) for row in splits['test'])
        ),
        'checkpoint_historical_train_val_verified': checkpoint_matches,
        'subject_identity_verified': False,
        'historical_test_eligible_as_new_independent_test': False,
    }


def audit(root, config):
    return recover_source(root, config)[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tongue_features.yaml')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    print(json.dumps(audit(ROOT, config), indent=2))


if __name__ == '__main__':
    main()
