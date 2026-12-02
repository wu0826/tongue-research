"""Run the paired ConvNeXt ROI RSI after the four-segmenter run completes."""
import argparse
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_runtime(config):
    threads = str(config['runtime']['cpu_threads'])
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = threads
    os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
    os.environ['KMP_BLOCKTIME'] = '0'

    import torch

    torch.set_num_threads(config['runtime']['cpu_threads'])
    torch.set_num_interop_threads(config['runtime']['interop_threads'])
    torch.set_float32_matmul_precision('highest')
    if not torch.cuda.is_available():
        raise RuntimeError('Paired ROI RSI requires CUDA')
    return torch.device('cuda:0')


def setup(config):
    import torch

    from scripts.audit_segmentation_rsi_inputs import recover_source
    from scripts.run_segmentation_rsi import prepare_dependencies
    from scripts.validate_segmentation_rsi_baseline import verified_segmenter
    from trainers.segmentation_rsi import build_segmenter

    base = yaml.safe_load((ROOT / config['base_config']).read_text(encoding='utf-8'))
    upstream = json.loads((ROOT / config['segmentation_report']).read_text(encoding='utf-8'))
    if upstream['status'] != 'complete' or set(upstream['segmentation']) != set(base['segmentation']['models']):
        raise ValueError('Wait for all four upstream segmentation jobs to finish')
    if upstream['config']['segmentation']['epochs'] != 20 or upstream['test_model_inference']:
        raise ValueError('Unexpected upstream segmentation protocol')
    prepare_dependencies(base)
    source = yaml.safe_load((ROOT / base['source_config']).read_text(encoding='utf-8'))
    parts, labelled, audit = recover_source(ROOT, source)
    name = config['segmenter']
    path, sha, options, epoch = verified_segmenter({'model': name, 'report': config['segmentation_report']}, audit)
    model = build_segmenter(name, ROOT, options, initialize=False)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    return base, source, parts, labelled, audit, options, model.eval(), {'sha256': sha, 'epoch': epoch}


def with_sample_ids(rows):
    return [{**row, 'sample_id': 'tonguexpert:' + row['sid']} for row in rows]


def crops(images, masks, classification, variant='bbox_roi'):
    from scripts.run_segmentation_rsi import roi_view

    return [roi_view(image, mask, variant, classification)
            for image, mask in zip(images, masks, strict=True)]


def out_of_fold_rois(config, base, parts, rows, images, tasks, segmentation, device, *,
                     on_fold=None, variant='bbox_roi'):
    from torch.utils.data import Subset

    from datasets.tonguexpert_rsi import digest, grouped_folds
    from scripts.run_segmentation_rsi import development_masks
    from trainers.segmentation_rsi import cache_samples, fit_segmenter

    folds = grouped_folds(rows, tasks, config['out_of_fold_splits'], config['seeds'][0])
    group_folds = {row['group_id']: row['fold'] for row in folds}
    train = cache_samples(ROOT, parts['train'], segmentation)
    validation = cache_samples(ROOT, parts['val'], segmentation)
    cropped = [None] * len(rows)
    evidence = []
    for fold in range(config['out_of_fold_splits']):
        held = [index for index, row in enumerate(folds) if row['fold'] == fold]
        indices = [index for index, row in enumerate(parts['train'])
                   if group_folds.get(row['group_id']) != fold]
        included = {parts['train'][i]['group_id'] for i in indices}
        held_groups = {rows[index]['group_id'] for index in held}
        if included & held_groups:
            raise ValueError('ROI segmenter training overlaps held-out image groups')
        print(f'RSI OOF fold={fold + 1}/{config["out_of_fold_splits"]} training={len(indices)} held={len(held)}',
              flush=True)
        model, fit = fit_segmenter(ROOT, config['segmenter'], Subset(train, indices), validation, segmentation,
                                   config['seeds'][0], device)
        selected = [images[index] for index in held]
        masks = development_masks(model, config['segmenter'], selected, segmentation, device)
        for index, crop in zip(held, crops(selected, masks, base['classification'], variant), strict=True):
            cropped[index] = crop
        evidence.append({
            'fold': fold, 'train_images': len(indices), 'held_images': len(held),
            'train_id_sha256': digest(sorted(parts['train'][i]['sid'] for i in indices)),
            'held_id_sha256': digest(sorted(rows[i]['sid'] for i in held)),
            'empty_mask_fallbacks': sum(not mask.getbbox() for mask in masks), **fit,
        })
        del model
        if on_fold is not None:
            on_fold(evidence[-1])
    if any(view is None for view in cropped):
        raise ValueError('Some training images lack an out-of-fold ROI')
    return cropped, evidence


def acceptance(reports, arm, seeds):
    by_seed = [reports[arm][str(seed)] for seed in seeds]
    comparisons = ('delta_original', 'delta_paired_control')
    means = {
        key: {task: sum(item[key][task] for item in by_seed) / len(by_seed) for task in by_seed[0][key]}
        for key in comparisons
    }
    locked = by_seed[0]
    passed = all(value > 0 for key in comparisons for value in means[key].values())
    passed = passed and all(value > 0 for key in comparisons for value in locked[key].values())
    passed = passed and all(
        sum(item[key][task] > 0 for item in by_seed) > len(by_seed) // 2
        for key in comparisons for task in means[key]
    )
    return {'passed': passed, 'mean_deltas': means, 'locked_seed': seeds[0]}


def train(config):
    device = load_runtime(config)

    from datasets.tonguexpert import file_digest
    from datasets.tonguexpert_rsi import assert_disjoint, atomic_json, digest
    from scripts.predict_selected import load_selected
    from scripts.run_segmentation_rsi import development_masks, read_rgb
    from scripts.validate_segmentation_rsi_baseline import verify_baseline
    from trainers.segmentation_roi_rsi import cache_views, fit, paired_deltas, score
    from trainers.tonguexpert_rsi import save_state

    output = ROOT / config['output_dir']
    if output.exists():
        raise FileExistsError(f'An RSI run directory already exists: {output}')
    base, _, parts, labelled, audit, segmentation, segmenter, segmenter_info = setup(config)
    train_rows = with_sample_ids(labelled['train'])
    val_rows = with_sample_ids(labelled['val'])
    del labelled, parts['test']
    assert_disjoint(train_rows, val_rows)
    val_images = read_rgb(val_rows)
    val_masks = development_masks(segmenter.to(device), config['segmenter'], val_images, segmentation, device)
    del segmenter
    initial, checkpoint, tasks, reference = load_selected(config['classifier'], include_reference=True)
    preprocessing = checkpoint['preprocessing']
    val_views = cache_views(val_images, crops(val_images, val_masks, base['classification']), preprocessing)
    settings = config['training']
    baseline, _ = score(initial.to(device), 'original', val_views, val_rows, tasks, preprocessing, settings, device)
    initial.cpu()
    verify_baseline(baseline, reference, digest(sorted(row['sample_id'] for row in val_rows)))

    output.mkdir(parents=True, exist_ok=False)
    report = {
        'status': 'preparing_oof', 'config': config, 'config_sha256': digest(config), 'audit': audit,
        'segmenter': segmenter_info, 'initial_classifier_sha256': reference['checkpoint_sha256'],
        'development': {'train_images': len(train_rows), 'validation_images': len(val_rows),
                        'validation_mask_fallbacks': sum(not mask.getbbox() for mask in val_masks)},
        'original_reference': baseline, 'arms': {}, 'decisions': {}, 'test_model_inference': False,
    }
    method = output / 'development_methods.json'
    atomic_json(method, report)
    print('RSI verified: historical original-image baseline reproduced. Starting out-of-fold ROI.', flush=True)
    train_images = read_rgb(train_rows)
    rois, folds = out_of_fold_rois(config, base, parts, train_rows, train_images, tasks, segmentation, device)
    train_views = cache_views(train_images, rois, preprocessing)
    del train_images, rois
    report.update(status='training', oof_folds=folds)
    atomic_json(method, report)

    def run_arm(arm):
        report['arms'][arm] = {}
        for seed in config['seeds']:
            key = str(seed)
            control = report['arms']['original'][key]['validation'] if arm != 'original' else None
            state, result = fit(initial, arm, train_views, val_views, train_rows, val_rows, tasks, preprocessing,
                                settings, seed, device, baseline, control)
            result['delta_original'] = paired_deltas(result['validation'], baseline)
            if control is not None:
                result['delta_paired_control'] = paired_deltas(result['validation'], control)
            if seed == config['seeds'][0]:
                path = output / f'{arm}_best.pt'
                save_state(path, state)
                result.update(weight_file=path.name, weight_sha256=file_digest(path))
            report['arms'][arm][key] = result
            atomic_json(method, report)

    run_arm('original')
    run_arm('roi')
    report['decisions']['roi'] = acceptance(report['arms'], 'roi', config['seeds'])
    winner = 'roi' if report['decisions']['roi']['passed'] else None
    if winner is None:
        run_arm('dual')
        report['decisions']['dual'] = acceptance(report['arms'], 'dual', config['seeds'])
        winner = 'dual' if report['decisions']['dual']['passed'] else None
    report.update(status='development_complete', locked_arm=winner)
    atomic_json(method, report)
    print('RSI development complete. Locked arm: ' + str(winner), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/segmentation_roi_rsi_v1.yaml')
    args = parser.parse_args()
    train(yaml.safe_load(args.config.read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
