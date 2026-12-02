"""Fine-tune the dual-view classifier for every segmenter under the paired ROI protocol."""
import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_segmentation_roi_rsi import acceptance, crops, load_runtime, out_of_fold_rois, setup, with_sample_ids


def verify_trace(run, epochs, steps):
    if ([row['epoch'] for row in run['trace']] != list(range(1, epochs + 1))
            or run['optimizer_steps'] != steps or run['validation'] != run['trace'][run['epoch'] - 1]['validation']):
        raise ValueError('Incomplete or inconsistent paired training trace')


def cohort_key(fold):
    return tuple(fold[key] for key in ('fold', 'train_images', 'held_images', 'train_id_sha256', 'held_id_sha256'))


def comparison(arms, arm, seeds, fixed_reference, *, final):
    field = 'epoch20' if final else 'selected'
    runs, originals = arms[arm]['runs'], arms['original']['runs']
    results = {}
    for key in map(str, seeds):
        left = runs[key]['trace'][-1]['validation'] if final else runs[key]['validation']
        right = originals[key]['trace'][-1]['validation'] if final else originals[key]['validation']
        results[key] = {
            'delta_original': {task: left[task]['macro_f1'] - value['macro_f1']
                               for task, value in fixed_reference.items()},
            'delta_paired_control': {task: left[task]['macro_f1'] - value['macro_f1'] for task, value in right.items()},
        }
    return field, {**acceptance({arm: results}, arm, seeds), 'by_seed': results}


def select_segmenter(decisions):
    eligible = [name for name, values in decisions.items() if values['selected']['passed']]

    def rank(name):
        effects = decisions[name]['selected']['mean_deltas']
        return min(delta for control in effects.values() for delta in control.values())

    return max(eligible, key=rank) if eligible else None


def train(config):
    output = ROOT / config['output_dir']
    if output.exists():
        raise FileExistsError(output)
    parent_path = ROOT / config['parent_run'] / 'development_methods.json'
    parent = json.loads(parent_path.read_text(encoding='utf-8'))
    protocol = parent['config']
    if (parent['status'] != 'development_complete' or parent['test_model_inference']
            or protocol['training']['epochs'] != 20 or protocol['seeds'] != [42, 43, 44]):
        raise ValueError('Expected a completed 20-epoch three-seed development run')
    device = load_runtime(protocol)
    import torch

    from datasets.tonguexpert import file_digest
    from datasets.tonguexpert_rsi import assert_disjoint, atomic_json, digest
    from scripts.predict_selected import load_selected
    from scripts.run_segmentation_rsi import development_masks, read_rgb
    from scripts.validate_segmentation_rsi_baseline import verified_segmenter, verify_baseline
    from trainers.segmentation_roi_rsi import cache_views, fit, score
    from trainers.segmentation_rsi import build_segmenter
    from trainers.tonguexpert_rsi import save_state

    base, _, parts, labelled, audit, segmentation, yolo, yolo_info = setup(protocol)
    if (digest(protocol) != parent['config_sha256'] or audit != parent['audit'] or yolo_info != parent['segmenter']
            or len(set(config['segmenters'])) != len(config['segmenters'])
            or set(config['segmenters']) != set(base['segmentation']['models']) - {protocol['segmenter']}):
        raise ValueError('Parent settings, cohort, or segmenter list differ')
    train_rows = with_sample_ids(labelled['train'])
    val_rows = with_sample_ids(labelled['val'])
    del labelled, parts['test']
    assert_disjoint(train_rows, val_rows)
    if (len(train_rows), len(val_rows)) != (1284, 143):
        raise ValueError('Unexpected manual-labelled development counts')
    settings, seeds = protocol['training'], protocol['seeds']
    steps = settings['epochs'] * ((len(train_rows) + settings['batch_size'] - 1) // settings['batch_size'])
    initial, checkpoint, tasks, reference = load_selected(protocol['classifier'], include_reference=True)
    if reference['checkpoint_sha256'] != parent['initial_classifier_sha256']:
        raise ValueError('Parent classification initialization changed')
    preprocessing = checkpoint['preprocessing']
    val_images = read_rgb(val_rows)
    yolo_masks = development_masks(yolo.to(device), protocol['segmenter'], val_images, segmentation, device)
    del yolo
    views = cache_views(val_images, crops(val_images, yolo_masks, base['classification']), preprocessing)
    baseline, _ = score(initial.to(device), 'original', views, val_rows, tasks, preprocessing, settings, device)
    initial.cpu()
    del views, yolo_masks
    verify_baseline(baseline, reference, digest(sorted(row['sample_id'] for row in val_rows)))

    yolo_name = protocol['segmenter']
    arms = {'original': {'runs': parent['arms']['original']},
            yolo_name: {'segmenter': yolo_info, 'runs': parent['arms']['dual'], 'oof_folds': parent['oof_folds'],
                        'validation_mask_fallbacks': parent['development']['validation_mask_fallbacks']}}
    for arm in arms.values():
        for key in map(str, seeds):
            verify_trace(arm['runs'][key], settings['epochs'], steps)
        weight = arm['runs'][str(seeds[0])]
        if file_digest(parent_path.parent / weight['weight_file']) != weight['weight_sha256']:
            raise ValueError('Retained paired control weights changed')

    output.mkdir(parents=True, exist_ok=False)
    method = output / 'development_methods.json'
    report = {'status': 'running', 'config': config, 'config_sha256': digest(config), 'protocol': protocol,
              'parent_report_sha256': file_digest(parent_path), 'audit': audit, 'original_reference': baseline,
              'test_model_inference': False, 'classifier': protocol['classifier'], 'train_images': len(train_rows),
              'validation_images': len(val_rows), 'arms': arms, 'decisions': {}, 'locked_arm': None}

    def record_comparison(name):
        report['decisions'][name] = dict(comparison(arms, name, seeds, baseline, final=final) for final in (True, False))

    record_comparison(yolo_name)
    atomic_json(method, report)
    train_images = read_rgb(train_rows)
    print('Original baseline reproduced. Starting remaining paired 20-epoch arms.', flush=True)

    for name in config['segmenters']:
        path, sha, options, epoch = verified_segmenter({'model': name, 'report': protocol['segmentation_report']}, audit)
        if options != segmentation:
            raise ValueError('Segmentation training options differ across arms')
        model = build_segmenter(name, ROOT, options, initialize=False)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        masks = development_masks(model.to(device).eval(), name, val_images, options, device)
        del model
        val_views = cache_views(val_images, crops(val_images, masks, base['classification']), preprocessing)
        arm = {'segmenter': {'sha256': sha, 'epoch': epoch}, 'runs': {}, 'oof_folds': [],
               'validation_mask_fallbacks': sum(not mask.getbbox() for mask in masks)}
        arms[name] = arm
        report['active_arm'] = name
        atomic_json(method, report)

        def record_fold(fold):
            if cohort_key(fold) != cohort_key(arms[yolo_name]['oof_folds'][fold['fold']]):
                raise ValueError('Out-of-fold cohort differs from the paired YOLO protocol')
            arm['oof_folds'].append(fold)
            atomic_json(method, report)

        print(f'{name}: starting grouped out-of-fold segmentation.', flush=True)
        protocol_arm = {**protocol, 'segmenter': name}
        rois, _ = out_of_fold_rois(protocol_arm, base, parts, train_rows, train_images, tasks,
                                   options, device, on_fold=record_fold)
        train_views = cache_views(train_images, rois, preprocessing)
        del rois
        for seed in seeds:
            key = str(seed)
            print(f'{name}: ConvNeXt-Tiny dual view, seed={seed}, epochs={settings["epochs"]}', flush=True)
            control = arms['original']['runs'][key]['validation']
            state, result = fit(initial, 'dual', train_views, val_views, train_rows, val_rows, tasks, preprocessing,
                                settings, seed, device, baseline, control)
            verify_trace(result, settings['epochs'], steps)
            if seed == seeds[0]:
                best = output / f'{name}_best.pt'
                save_state(best, state)
                result.update(weight_file=best.name, weight_sha256=file_digest(best))
            del state
            arm['runs'][key] = result
            atomic_json(method, report)
        del train_views, val_views
        record_comparison(name)
        atomic_json(method, report)

    report.update(status='development_complete', active_arm=None, locked_arm=select_segmenter(report['decisions']))
    atomic_json(method, report)
    print(f'20-epoch development comparison complete. Locked arm: {report["locked_arm"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/segmentation_roi_four_segmenters_20epochs.yaml')
    train(yaml.safe_load(parser.parse_args().config.read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
