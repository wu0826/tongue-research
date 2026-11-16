"""Equal-size, source-pure subsets of the already audited fixed development cohort."""
import copy
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import yaml

from .mixed_tongue import load_mixed_config, load_mixed_registry, read_csv, TONGUEXPERT, SHEZHEN
from .shezhen import select_groups_exact
from .splits import image_hashes
from .tonguexpert import file_digest


def load_independent_config(path, root):
    root = Path(root)
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if config['scope'] != 'independent_sources_trial' or config['training_enabled'] is not True:
        raise ValueError('Independent trial is not enabled')
    if not 1 <= config['training']['epochs'] <= 3 or config['training']['batch_size'] != 8:
        raise ValueError('This authorization is limited to a short trial at physical batch8')
    mixed, baseline, policy = load_mixed_config(root / config['mixed_config'], root)
    mixed = copy.deepcopy(mixed)
    mixed['preprocessing'].update(config['preprocessing'])
    return config, mixed, baseline, policy


def equal_source_rows(rows, features, counts, seed):
    output = []
    by_id = {row['sample_id']: row for row in rows}
    feature_index = {row['sample_id']: row for row in features}
    for split, count in counts.items():
        primary = [row for row in rows if row['source_dataset'] == TONGUEXPERT and row['split'] == split]
        if len(primary) != count:
            raise ValueError('Primary frozen cohort does not match the requested equal sample count')
        output.extend(primary)
        native = [dict(row, consensus_positive_names=feature_index[row['sample_id']]['native_positive_names'])
                  for row in rows if row['source_dataset'] == SHEZHEN and row['split'] == split]
        chosen = select_groups_exact(native, count, seed)
        output.extend(by_id[row['sample_id']] for row in chosen)
    validate_equal_rows(output, counts)
    # Keep every selected group intact, including groups with multiple distinct images.
    parent_groups, selected_groups = defaultdict(set), defaultdict(set)
    for row in rows:
        parent_groups[row['group_id']].add(row['sample_id'])
    for row in output:
        selected_groups[row['group_id']].add(row['sample_id'])
    if any(values != parent_groups[key] for key, values in selected_groups.items()):
        raise ValueError('Selection split a protected image group')
    return output


def validate_equal_rows(rows, counts):
    expected = Counter({(source, split): count for source in (TONGUEXPERT, SHEZHEN) for split, count in counts.items()})
    if Counter((row['source_dataset'], row['split']) for row in rows) != expected:
        raise ValueError('Source counts or split ratios differ')
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('Repeated sample ID')
    for field in ('sha256', 'pixel_sha256', 'group_id'):
        if {row[field] for row in rows if row['split'] == 'train'} & {row[field] for row in rows if row['split'] == 'val'}:
            raise ValueError('Known group/hash leakage between train and validation')
    if len({row['pixel_sha256'] for row in rows}) != len(rows):
        raise ValueError('Repeated pixel content in the source comparison')


def prepare_independent_data(config, mixed, baseline, root):
    root = Path(root)
    parent, parent_metadata = load_mixed_registry(mixed, baseline, root)
    directory = root / config['data_dir']
    path = directory / 'metadata.json'
    if path.exists():
        metadata = json.loads(path.read_text(encoding='utf-8'))
        if (metadata['parent_manifest_sha256'] != parent_metadata['manifest_sha256'] or
                metadata['equal_samples'] != config['equal_samples'] or metadata['seed'] != config['seed']):
            raise ValueError('Equal source cohort belongs to another protocol')
        rows = []
        for source, digest in metadata['manifest_sha256'].items():
            manifest = directory / (source + '.csv')
            if file_digest(manifest) != digest:
                raise ValueError('Frozen equal source manifest changed')
            rows.extend(read_csv(manifest))
        parent_index = {row['sample_id']: row for row in parent}
        if any(row != parent_index.get(row['sample_id']) for row in rows):
            raise ValueError('Equal source subset differs from the audited parent')
        validate_equal_rows(rows, config['equal_samples'])
        return rows, metadata
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError('Incomplete equal cohort directory; use a new version')
    features = read_csv(root / mixed['source_feature_manifest'])
    rows = equal_source_rows(parent, features, config['equal_samples'], config['seed'])
    te_all = read_csv(root / mixed['tonguexpert_parent'])
    native_all = read_csv(root / mixed['shezhen_registry'])
    native_index = {row['sample_id']: row for row in native_all}
    test_pixels = {row['pixel_sha256'] for row in te_all if row['split'] == 'test'} | {
        row['pixel_sha256'] for row in native_all if row['source_split'] == 'test'}
    native_groups = defaultdict(set)
    for row in native_all:
        native_groups[row['group_id']].add(row['source_split'])
    for row in rows:
        if row['pixel_sha256'] in test_pixels:
            raise ValueError('An equal development sample overlaps a reserved test')
        if row['source_dataset'] == SHEZHEN and native_groups[native_index[row['sample_id']]['group_id']] != {row['split']}:
            raise ValueError('A native image group crossed published splits')
        if image_hashes(root / row['image_path']) != (row['sha256'], row['pixel_sha256']):
            raise ValueError('Audited image content changed')
    directory.mkdir(parents=True, exist_ok=True)
    digests = {}
    for source in (TONGUEXPERT, SHEZHEN):
        manifest = directory / (source + '.csv')
        with manifest.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(parent[0]))
            writer.writeheader()
            writer.writerows(row for row in rows if row['source_dataset'] == source)
        digests[source] = file_digest(manifest)
    metadata = {'seed': config['seed'], 'equal_samples': config['equal_samples'],
                'parent_manifest_sha256': parent_metadata['manifest_sha256'], 'manifest_sha256': digests,
                'image_contents_verified': len(rows), 'known_group_hash_overlap': 0, 'test_pixel_overlap': 0,
                'source_groups_preserved': True, 'patient_identity_verified': False, 'test_evaluated': False}
    path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return rows, metadata
