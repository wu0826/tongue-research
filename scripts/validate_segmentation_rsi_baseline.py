"""Reproduce fixed-classifier baselines before paired development comparison."""
import argparse
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify_baseline(metrics, reference, cohort_sha, repeat=None):
    historical = reference['validation']
    if historical['exposure_sha256'] != cohort_sha:
        raise ValueError('The development cohort differs from the checkpoint reference')
    for task, current in metrics.items():
        if sum(any(row[index] for row in current['confusion_matrix'])
               for index in range(len(current['confusion_matrix']))) < 2:
            raise ValueError(f'Original-image predictions collapsed to one class: {task}')
        if reference['evaluation_kind'] == 'online':
            if current['confusion_matrix'] != historical['tasks'][task]['confusion_matrix']:
                raise ValueError(f'Original-image result differs from the historical matrix: {task}')
        elif repeat is None or current['confusion_matrix'] != repeat[task]['confusion_matrix']:
            raise ValueError(f'Original-image result is unstable across batch sizes: {task}')


def verified_segmenter(item, audit):
    from datasets.tonguexpert import file_digest
    from datasets.tonguexpert_rsi import digest

    report_path = ROOT / item['report']
    record = json.loads(report_path.read_text(encoding='utf-8'))
    name = item['model']
    if record['config_sha256'] != digest(record['config']) or record['audit'] != audit:
        raise ValueError(f'Segmentation run settings or audited data differ: {name}')
    fit = record['segmentation'][name]
    if len(fit['epochs']) != record['config']['segmentation']['epochs']:
        raise ValueError(f'Segmentation training trace is incomplete: {name}')
    if 'weight_file' in fit:
        path, sha = report_path.parent / fit['weight_file'], fit['weight_sha256']
    elif record['best_development_candidate']['segmenter'] == name:
        path, sha = report_path.parent / 'best_segmenter.pt', record['segmenter_sha256']
    else:
        raise ValueError(f'No retained segmentation weights for {name}')
    if file_digest(path) != sha:
        raise ValueError(f'Segmentation weight SHA256 differs: {name}')
    return path, sha, record['config']['segmentation'], fit['best_epoch']


def run(config):
    output = ROOT / config['output']
    if output.exists():
        raise FileExistsError(f'The development check already exists at {output}')
    runtime = config['runtime']
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = str(runtime['cpu_threads'])
    os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
    os.environ['KMP_BLOCKTIME'] = '0'

    import torch

    from datasets.tonguexpert_rsi import atomic_json, digest
    from scripts.audit_segmentation_rsi_inputs import recover_source
    from scripts.predict_selected import load_selected
    from scripts.run_segmentation_rsi import compare, development_masks, evaluate, prepare_dependencies, read_rgb
    from trainers.segmentation_rsi import build_segmenter

    torch.set_num_threads(runtime['cpu_threads'])
    torch.set_num_interop_threads(runtime['interop_threads'])
    torch.set_float32_matmul_precision('highest')
    device = torch.device(runtime['device'])
    base = yaml.safe_load((ROOT / config['base_config']).read_text(encoding='utf-8'))
    prepare_dependencies(base)
    source_config = yaml.safe_load((ROOT / base['source_config']).read_text(encoding='utf-8'))
    splits, labelled, audit = recover_source(ROOT, source_config)
    rows = labelled['val']
    test_counts = {
        'images': len(splits['test']),
        'labelled_images': len(labelled['test']),
        'by_task': {task: sum(row[task] >= 0 for row in labelled['test']) for task in source_config['tasks']},
    }
    del splits, labelled
    print('Verified source. Historical test metadata: ' + json.dumps(test_counts), flush=True)

    cohort_sha = digest(sorted('tonguexpert:' + row['sid'] for row in rows))
    images = read_rgb(rows)
    baseline_inputs = [None] * len(rows)
    settings = base['classification']
    baselines, comparisons, models = {}, [], {}
    for name in config['classification_models']:
        model, preprocessing, tasks, reference = load_selected(name, device, include_reference=True)
        metrics, predictions = evaluate(
            model, preprocessing, tasks, rows, images, baseline_inputs, 'original', settings, device
        )
        repeat = None
        if reference['evaluation_kind'] != 'online':
            repeat, repeated_predictions = evaluate(model, preprocessing, tasks, rows, images, baseline_inputs,
                                                    'original', {**settings, 'batch_size': 1}, device)
            if predictions != repeated_predictions:
                raise ValueError(f'Original-image predictions differ across batch sizes: {name}')
        verify_baseline(metrics, reference, cohort_sha, repeat)
        baselines[name] = {
            'metrics': metrics, 'checkpoint_sha256': reference['checkpoint_sha256'],
            'verification': 'historical_confusion_matrices' if repeat is None else 'batch_size_repeat',
        }
        models[name] = (model, preprocessing, tasks)
        print(f'{name}: original-image baseline verified', flush=True)

    for item in config['segmenters']:
        name = item['model']
        path, sha, segmentation, best_epoch = verified_segmenter(item, audit)
        segmenter = build_segmenter(name, ROOT, segmentation, initialize=False)
        segmenter.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        masks = development_masks(segmenter.to(device).eval(), name, images, segmentation, device)
        del segmenter
        for classifier, (model, preprocessing, tasks) in models.items():
            metrics, _ = evaluate(model, preprocessing, tasks, rows, images, masks, 'masked_roi', settings, device)
            result = compare(classifier, name, 'masked_roi', metrics, baselines[classifier]['metrics'], masks)
            result.update(training_epochs=segmentation['epochs'], best_epoch=best_epoch, segmenter_sha256=sha)
            comparisons.append(result)
            print(f'{classifier} / {name}: ' + json.dumps(result['macro_f1_deltas']), flush=True)

    atomic_json(output, {
        'status': 'development_diagnostic_complete',
        'config': config,
        'torch': str(torch.__version__),
        'audit': audit,
        'test_counts': test_counts,
        'test_model_inference': False,
        'baseline': baselines,
        'comparisons': comparisons,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/segmentation_rsi_baseline_check.yaml')
    args = parser.parse_args()
    run(yaml.safe_load(args.config.read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
