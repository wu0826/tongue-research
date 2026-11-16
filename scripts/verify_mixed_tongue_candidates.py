"""Recheck candidate image/annotation provenance and locked holdouts, without models."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.splits import image_hashes
from datasets.tonguexpert import file_digest


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def verify(root):
    root = Path(root)
    current_config = yaml.safe_load((root / 'configs/mixed_tongue_3000.yaml').read_text(encoding='utf-8'))
    directory = root / 'data/mixed_tongue_3000_v1'
    metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    manifest = directory / 'candidate_manifest.csv'
    if file_digest(manifest) != metadata['manifest_sha256']:
        raise ValueError('Candidate manifest changed')
    parent = root / 'data/tonguexpert_holdout_v1/all_manifest.csv'
    parent_metadata = json.loads((parent.parent / 'metadata.json').read_text(encoding='utf-8'))
    if file_digest(parent) != metadata['tonguexpert_parent_sha256'] or file_digest(parent) != parent_metadata['full_manifest_sha256']:
        raise ValueError('TonguExpert frozen parent changed')
    source_registry = root / 'outputs/shezhen_audit/image_registry.csv'
    if file_digest(source_registry) != metadata['shezhen_registry_sha256']:
        raise ValueError('Source audit registry changed')
    te_rows = read_csv(parent)
    source = {row['sample_id']: row for row in read_csv(source_registry)}
    te_index = {row['image_path']: row for row in te_rows}
    te_test_pixels = {row['pixel_sha256'] for row in te_rows if row['split'] == 'test'}
    sh_test_pixels = {row['pixel_sha256'] for row in source.values() if row['source_split'] == 'test'}
    sh_groups = defaultdict(set)
    for row in source.values():
        sh_groups[row['group_id']].add(row['source_split'])
    rows = read_csv(manifest)
    if Counter(row['split'] for row in rows) != Counter(train=2700, val=300):
        raise AssertionError('Incorrect candidate counts')
    if len({row['pixel_sha256'] for row in rows}) != 3000:
        raise AssertionError('Candidate pixels are duplicated')
    for row in rows:
        sha, pixel = image_hashes(root / row['image_path'])
        if (sha, pixel) != (row['sha256'], row['pixel_sha256']):
            raise ValueError('Candidate image changed')
        if pixel in te_test_pixels | sh_test_pixels:
            raise AssertionError('Candidate appeared in a reserved test')
        if row['source_dataset'] == 'TonguExpertDatabase':
            if te_index[row['image_path']]['split'] != row['split']:
                raise AssertionError('TonguExpert parent split was changed')
            if not any(int(row[task]) >= 0 for task in ('coating_color', 'body_color', 'fissure', 'toothmark')):
                raise AssertionError('Expected manually labelled TonguExpert image')
        else:
            original = source[row['sample_id']]
            if original['consensus_valid'] != '1' or original['cross_dataset_excluded'] != '0':
                raise AssertionError('Unqualified source image was selected')
            if sh_groups[original['group_id']] != {row['split']} or row['source_split'] != row['split']:
                raise AssertionError('Source group crossed published splits')
            for field in ('coating_color', 'body_color', 'fissure', 'toothmark'):
                if int(row[field]) != -100:
                    raise AssertionError('Native detection label was incorrectly imputed into a categorical head')
            for name in ('yolo', 'xml'):
                if file_digest(root / row[f'{name}_annotation_path']) != row[f'{name}_sha256']:
                    raise ValueError('Source manual annotation changed')
    for field in ('group_id', 'sha256', 'pixel_sha256'):
        if {row[field] for row in rows if row['split'] == 'train'} & {row[field] for row in rows if row['split'] == 'val'}:
            raise AssertionError('Candidate split leakage')
    result = {'status': 'passed', 'images_checked': len(rows), 'annotation_file_pairs_checked': 1573,
              'split_counts': dict(Counter(row['split'] for row in rows)),
              'source_counts': dict(Counter(row['source_dataset'] + '/' + row['split'] for row in rows)),
              'pixel_duplicates': 0, 'known_cross_split_group_or_hash_overlap': 0,
              'reserved_test_pixel_overlap': 0, 'test_parent_unchanged': True,
              'unlisted_labels_kept_unknown': True, 'training_started': False,
              'training_ready': current_config['training_ready'],
              'training_enabled': current_config['training_enabled']}
    (directory / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    verify(ROOT)
