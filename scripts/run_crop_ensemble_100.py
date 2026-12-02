"""Run paired whole-image and masked-crop four-model development experiments."""
import argparse
from contextlib import contextmanager
import json
import msvcrt
import os
from pathlib import Path
from statistics import mean
import sys
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_segmentation_roi_rsi import crops, load_runtime, out_of_fold_rois, setup, with_sample_ids

ARMS = ('original', 'roi')
SCORES = ('accuracy', 'auc', 'precision', 'recall', 'macro_f1')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


@contextmanager
def run_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'execution.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def cohort_evidence(rows, tasks):
    return [{key: row[key] for key in ('sample_id', 'group_id', 'sha256', 'pixel_sha256', *tasks)}
            for row in rows]


def prepare(config, output, device):
    import torch
    from datasets.tonguexpert import file_digest
    from datasets.tonguexpert_rsi import assert_disjoint, atomic_json, digest
    from scripts.run_segmentation_rsi import development_masks, read_rgb
    from trainers.segmentation_roi_rsi import cache_views
    from trainers.tonguexpert_rsi import save_state

    base, source, parts, labelled, audit, segmentation, segmenter, segmenter_info = setup(config)
    train, val = [with_sample_ids(labelled[split]) for split in ('train', 'val')]
    del parts['test'], labelled['test']
    assert_disjoint(train, val)
    if (len(train), len(val)) != (1284, 143):
        raise ValueError('The cohort differs from the checkpoint-verified development split')
    tasks = source['tasks']
    protocol = {
        'scope': 'tongue_phenotype_development',
        'config': config, 'audit': audit, 'segmenter': segmenter_info,
        'segmenter_training': segmentation, 'crop': base['classification'],
        'train': cohort_evidence(train, tasks), 'development': cohort_evidence(val, tasks),
        'checkpoint_manifest': read(ROOT / 'checkpoints/manifest.json'),
        'yolo_initialization_sha256': file_digest(Path(segmentation['yolo_initialization']['path'])),
        'epoch_selection': ['maximum macro_f1 across tasks', 'maximum accuracy across tasks', 'earliest epoch'],
        'ensemble_weights': {model: 1 / len(config['models']) for model in config['models']},
        'test_model_inference': False,
    }
    if protocol['yolo_initialization_sha256'] != segmentation['yolo_initialization']['sha256']:
        raise ValueError('Unexpected YOLO initialization')
    protocol['signature'] = digest(protocol)
    protocol_path = output / 'protocol.json'
    if protocol_path.exists() and read(protocol_path)['signature'] != protocol['signature']:
        raise ValueError('Existing experiment has a different protocol or input fingerprints')
    atomic_json(protocol_path, protocol)
    print('Verified 1284 training and 143 development labels against all four checkpoint split fingerprints.', flush=True)

    # The retained four members use the same 336 × 336 deterministic letterbox.
    layout = {'image_size': [336, 336], 'resize_mode': 'letterbox', 'normalize': False}
    views_path = output / 'views_uint8.pt'
    if views_path.exists() and (output / 'crop_audit.json').exists():
        views = torch.load(views_path, map_location='cpu', weights_only=True)
        if views['signature'] != protocol['signature']:
            raise ValueError('Crop cache belongs to a different protocol')
        return sources_ready(source, train, val, views, layout)

    print('Preparing development masks from the locked YOLO11s-seg checkpoint.', flush=True)
    val_images = read_rgb(val)
    val_masks = development_masks(segmenter.to(device), config['segmenter'], val_images, segmentation, device)
    del segmenter
    torch.cuda.empty_cache()
    val_views = cache_views(val_images, crops(val_images, val_masks, base['classification'], config['crop_view']), layout)
    validation_fallbacks = sum(not mask.getbbox() for mask in val_masks)
    del val_images, val_masks
    train_images = read_rgb(train)
    train_crops, folds = out_of_fold_rois(
        config, base, parts, train, train_images, tasks, segmentation, device,
        on_fold=lambda fold: print(f"Completed ROI fold {fold['fold'] + 1}: {fold['held_images']} images", flush=True),
        variant=config['crop_view'],
    )
    train_views = cache_views(train_images, train_crops, layout)
    views = {'signature': protocol['signature'], 'train': train_views, 'development': val_views}
    save_state(views_path, views)
    atomic_json(output / 'crop_audit.json', {
        'signature': protocol['signature'], 'oof_folds': folds,
        'development_empty_mask_fallbacks': validation_fallbacks,
    })
    return sources_ready(source, train, val, views, layout)


def sources_ready(source, train, val, views, layout):
    return source['tasks'], train, val, views['train'], views['development'], layout


def rank_epoch(metrics):
    return tuple(mean(row[metric] for row in metrics.values()) for metric in ('macro_f1', 'accuracy'))


def train_pair(config, output, device, model_name, seed, tasks, train, val, train_views, val_views, layout):
    import torch
    from datasets.tonguexpert_rsi import atomic_json
    from scripts.predict_selected import load_selected
    from trainers.segmentation_roi_rsi import fit, score
    from trainers.tonguexpert_rsi import save_state

    model, initial, model_tasks = load_selected(model_name)
    prep = initial['preprocessing']
    if model_tasks != tasks or prep['image_size'] != layout['image_size'] or prep['resize_mode'] != layout['resize_mode']:
        raise ValueError(f'Unexpected label schema or preprocessing layout for {model_name}')
    settings = config['training']
    original_reference, _ = score(model.to(device), 'original', val_views, val, tasks, prep, settings, device)
    model.cpu()
    for arm in ARMS:
        directory = output / 'runs' / model_name / str(seed) / arm
        directory.mkdir(parents=True, exist_ok=True)
        result_path = directory / 'result.json'
        state_path = directory / 'best.pt'
        if result_path.exists():
            if not state_path.is_file():
                raise FileNotFoundError(state_path)
            continue

        def on_epoch(item, probabilities, best_epoch):
            atomic_json(directory / f"epoch_{item['epoch']:03d}.json",
                        {**item, 'probabilities': probabilities})
            atomic_json(output / 'progress.json', {
                'status': 'training', 'model': model_name, 'seed': seed, 'arm': arm,
                'epoch': item['epoch'], 'epochs': settings['epochs'], 'selected_so_far': best_epoch,
            })

        print(f'Starting {model_name} seed={seed} arm={arm}.', flush=True)
        state, result = fit(model, arm, train_views, val_views, train, val, tasks, prep, settings, seed,
                            device, original_reference, rank_epoch=rank_epoch, run_dir=directory, on_epoch=on_epoch)
        if [item['epoch'] for item in result['trace']] != list(range(1, settings['epochs'] + 1)):
            raise ValueError(f'Incomplete epoch trace: {directory}')
        save_state(state_path, state)
        atomic_json(result_path, {'best_epoch': result['epoch'], 'steps': result['optimizer_steps']})
        torch.cuda.empty_cache()


def spread(metrics):
    return {**metrics, 'mean': {key: mean(row[key] for row in metrics['tasks'].values()) for key in SCORES}}


def summarize(config, output, val, tasks):
    import numpy as np
    from datasets.tonguexpert_rsi import atomic_json
    from evaluators.tonguexpert_ensemble import bootstrap_scores, group_weights, intervals, metrics_for

    terminal = config['training']['epochs']
    samples = group_weights(val, config['bootstrap']['draws'], config['bootstrap']['seed'])
    summary = {}
    for seed in config['seeds']:
        seed_entry = summary[str(seed)] = {}
        for endpoint in ('development_selected', 'epoch_100'):
            by_arm, by_boot = {}, {}
            for arm in ARMS:
                members, all_probs, by_boot[arm] = {}, [], {}
                for model in config['models']:
                    directory = output / 'runs' / model / str(seed) / arm
                    result = read(directory / 'result.json')
                    if not all((directory / f'epoch_{epoch:03d}.json').is_file() for epoch in range(1, terminal + 1)):
                        raise ValueError(f'Missing raw epoch record: {directory}')
                    epoch = result['best_epoch'] if endpoint == 'development_selected' else terminal
                    item = read(directory / f'epoch_{epoch:03d}.json')
                    probabilities = {task: np.asarray(values) for task, values in item['probabilities'].items()}
                    metrics = spread(metrics_for(probabilities, val, tasks))
                    for task in tasks:
                        for key in SCORES:
                            np.testing.assert_allclose(metrics['tasks'][task][key], item['validation'][task][key])
                    members[model] = {'epoch': epoch, 'metrics': metrics}
                    by_boot[arm][model] = bootstrap_scores(probabilities, val, tasks, samples)
                    all_probs.append(probabilities)
                probabilities = {task: np.mean([member[task] for member in all_probs], axis=0) for task in tasks}
                by_boot[arm]['ensemble'] = bootstrap_scores(probabilities, val, tasks, samples)
                members['ensemble'] = {'epoch': {model: members[model]['epoch'] for model in config['models']},
                                       'metrics': spread(metrics_for(probabilities, val, tasks)),
                                       'probabilities': {task: values.tolist() for task, values in probabilities.items()}}
                by_arm[arm] = members

            def contrast(model, arm, reference_model, reference_arm):
                source = by_arm[arm][model]['metrics']
                target = by_arm[reference_arm][reference_model]['metrics']
                uncertainty = intervals(by_boot[arm][model], by_boot[reference_arm][reference_model])
                points = {'mean': source['mean'], **source['tasks']}
                references = {'mean': target['mean'], **target['tasks']}
                return {task: {key: {**uncertainty[task][key], 'delta': row[key] - references[task][key]}
                               for key in ('accuracy', 'macro_f1')} for task, row in points.items()}

            crop_deltas = {model: contrast(model, 'roi', model, 'original') for model in (*config['models'], 'ensemble')}
            ensemble_deltas = {arm: {model: contrast('ensemble', arm, model, arm)
                                     for model in config['models']} for arm in ARMS}
            seed_entry[endpoint] = {'arms': by_arm, 'crop_minus_original': crop_deltas,
                                    'ensemble_minus_member': ensemble_deltas}

    report = {'status': 'development_complete', 'test_model_inference': False, 'config': config,
              'protocol_sha256': read(output / 'protocol.json')['signature'], 'seeds': summary}
    atomic_json(output / 'development_methods.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/crop_ensemble_100.yaml')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    from datasets.tonguexpert_rsi import atomic_json

    output = ROOT / config['output_dir']
    with run_lock(output):
        atomic_json(output / 'process.json', {'pid': os.getpid()})
        try:
            atomic_json(output / 'progress.json', {'status': 'preparing_crops'})
            device = load_runtime(config)
            tasks, train, val, train_views, val_views, layout = prepare(config, output, device)
            for model in config['models']:
                for seed in config['seeds']:
                    train_pair(config, output, device, model, seed, tasks, train, val, train_views, val_views, layout)
            atomic_json(output / 'progress.json', {'status': 'summarizing'})
            summarize(config, output, val, tasks)
            atomic_json(output / 'progress.json', {'status': 'development_complete'})
        except BaseException:
            atomic_json(output / 'progress.json', {'status': 'failed', 'error': traceback.format_exc()})
            raise


if __name__ == '__main__':
    main()
