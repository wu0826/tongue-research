"""Immutable source-paired plans with identical primary exposure and update counts."""
from contextlib import contextmanager
import copy
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import yaml

from .mixed_tongue import load_mixed_config, load_mixed_registry, read_csv, mixed_collate, TONGUEXPERT, SHEZHEN
from .tonguexpert import file_digest


def stable_seed(*values):
    return int(hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()[:8], 16)


def load_comparison_config(path, root, seed=42, microbatch=None):
    root = Path(root)
    profile = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    plan = yaml.safe_load((root / profile['protocol_config']).read_text(encoding='utf-8'))
    config, baseline, policy = load_mixed_config(root / plan['base_config'], root)
    if profile['scope'] != 'dataset_comparison' or profile['group'] not in {'A', 'B'}:
        raise ValueError('Invalid source comparison profile')
    if seed not in plan['seeds']:
        raise ValueError('Seed is not in the predeclared comparison protocol')
    config = copy.deepcopy(config)
    config['training'].update(plan['training'])
    if microbatch is not None:
        config['training']['physical_microbatch_size'] = int(microbatch)
    if not 1 <= config['training']['physical_microbatch_size'] <= plan['native_batch_size']:
        raise ValueError('Invalid physical microbatch size')
    if config['training']['epochs'] != 100 or plan['checkpoints'] != [20, 100]:
        raise ValueError('This registered experiment requires a 100-epoch trajectory and 20/100 snapshots')
    config.update(seed=seed, experiment_kind=plan['protocol'], output_dir=plan['output_dir'],
                  training_enabled=profile['training_enabled'] is True and plan['training_enabled'] is True,
                  comparison={'group': profile['group'], 'data_dir': plan['data_dir'],
                              'native_batch_size': plan['native_batch_size'], 'checkpoints': plan['checkpoints'],
                              'expected_updates_per_epoch': plan['expected_updates_per_epoch']})
    implementation = ['datasets/source_comparison.py', 'datasets/mixed_tongue.py', 'datasets/transforms.py',
                      'models/mixed_tongue.py', 'models/tongue_transfer.py', 'trainers/source_comparison.py',
                      'trainers/mixed_tongue.py', 'trainers/transfer_trainer.py', 'trainers/precision.py']
    config['comparison']['implementation_sha256'] = {name: file_digest(root / name) for name in implementation}
    return config, baseline, policy, plan


def build_epoch_plan(primary_ids, native_ids, seed, epoch, native_batch_size=4):
    if not primary_ids or not native_ids or native_batch_size < 1:
        raise ValueError('Both source pools and a positive batch size are required')
    if len(set(primary_ids)) != len(primary_ids) or len(set(native_ids)) != len(native_ids) or set(primary_ids) & set(native_ids):
        raise ValueError('Duplicate or overlapping source IDs')
    steps = (len(native_ids) + native_batch_size - 1) // native_batch_size
    if len(primary_ids) < steps:
        raise ValueError('Cannot provide a primary sample in every logical update')
    te_rng = np.random.RandomState(stable_seed(seed, epoch, 'primary_order'))
    native_rng = np.random.RandomState(stable_seed(seed, epoch, 'native_order'))
    primary = te_rng.permutation(primary_ids).tolist()
    native = native_rng.permutation(native_ids).tolist()
    small, remainder = divmod(len(primary), steps)
    sizes = te_rng.permutation([small + 1] * remainder + [small] * (steps - remainder)).tolist()
    cursor, batches = 0, []
    for step, size in enumerate(sizes):
        batches.append({'primary': primary[cursor:cursor + size],
                        'native': native[step * native_batch_size:(step + 1) * native_batch_size]})
        cursor += size
    return {'seed': seed, 'epoch': epoch, 'steps': steps, 'batches': batches}


@contextmanager
def local_python_rng(seed):
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


def planned_batch(dataset, index_by_id, identifiers, seed, epoch):
    samples = []
    for identifier in identifiers:
        with local_python_rng(stable_seed(seed, epoch, identifier, 'augmentation')):
            samples.append(dataset[index_by_id[identifier]])
    return mixed_collate(samples)


def id_digest(values):
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


def prepare_comparison_data(config, baseline, plan, root):
    root = Path(root)
    rows, parent_metadata = load_mixed_registry(config, baseline, root)
    destination = root / config['comparison']['data_dir']
    metadata_path = destination / 'metadata.json'
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if metadata['parent_manifest_sha256'] != parent_metadata['manifest_sha256']:
            raise ValueError('Comparison parent manifest changed')
        if metadata['protocol'] != plan['protocol'] or metadata['seeds'] != plan['seeds'] or metadata['epochs'] != config['training']['epochs']:
            raise ValueError('Prepared comparison belongs to a different protocol')
        for name, digest in metadata['files'].items():
            if file_digest(destination / name) != digest:
                raise ValueError('Frozen comparison file changed')
        for group in ('A', 'B'):
            expected = [row for row in rows if group == 'B' or row['source_dataset'] == TONGUEXPERT]
            if read_csv(destination / (group + '_manifest.csv')) != expected:
                raise ValueError('Comparison rows differ from the frozen parent')
        return metadata
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Incomplete comparison data directory; choose a new version')
    destination.mkdir(parents=True)
    files = {}
    for group in ('A', 'B'):
        selected = [row for row in rows if group == 'B' or row['source_dataset'] == TONGUEXPERT]
        path = destination / (group + '_manifest.csv')
        with path.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(selected)
        files[path.name] = file_digest(path)
    primary = [row['sample_id'] for row in rows if row['split'] == 'train' and row['source_dataset'] == TONGUEXPERT]
    native = [row['sample_id'] for row in rows if row['split'] == 'train' and row['source_dataset'] == SHEZHEN]
    for seed in plan['seeds']:
        folder = destination / f'seed{seed}'
        folder.mkdir()
        for epoch in range(1, config['training']['epochs'] + 1):
            schedule = build_epoch_plan(primary, native, seed, epoch, plan['native_batch_size'])
            if schedule['steps'] != plan['expected_updates_per_epoch']:
                raise ValueError('Prepared update count differs from registered protocol')
            path = folder / f'epoch{epoch:03d}.json'
            path.write_text(json.dumps(schedule, separators=(',', ':')), encoding='utf-8')
            files[path.relative_to(destination).as_posix()] = file_digest(path)
    metadata = {'protocol': plan['protocol'], 'seeds': plan['seeds'], 'epochs': config['training']['epochs'],
                'parent_manifest_sha256': parent_metadata['manifest_sha256'], 'files': files,
                'primary_train_images': len(primary), 'native_train_images': len(native),
                'updates_per_epoch': plan['expected_updates_per_epoch'], 'test_evaluated': False}
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata
