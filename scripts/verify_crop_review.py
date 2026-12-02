"""Re-infer retained checkpoints on the pinned phenotype development images."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.reanalyze_fusion_contrast import read_record, require


def main(config):
    import torch
    from datasets.splits import image_hashes
    from datasets.tonguexpert import file_digest
    from datasets.tonguexpert_rsi import atomic_json, digest
    from evaluators.tonguexpert_ensemble import bootstrap_scores, group_weights, intervals
    from scripts.predict_selected import load_selected
    from scripts.run_segmentation_roi_margin_rsi import assert_reproduced, reference_masks
    from scripts.run_segmentation_roi_rsi import crops
    from scripts.run_segmentation_rsi import development_masks, evaluate, prepare_dependencies, read_rgb
    from scripts.validate_segmentation_rsi_baseline import verified_segmenter, verify_baseline
    from trainers.segmentation_roi_rsi import DualViewClassifier, cache_views, score
    from trainers.segmentation_rsi import build_segmenter

    def read(path):
        return read_record(ROOT / path)[0]

    out = ROOT / config['output']
    require(not out.exists(), 'The verification output already exists')
    directory = Path(config['ensemble_directory'])
    lock = read(directory / 'final_selection.json')
    protocol = read(directory / 'protocol.json')
    protocol_hash = file_digest(ROOT / directory / 'protocol.json')
    require(protocol_hash == lock['protocol_sha256'] and lock['test_used_for_selection'] is False
            and protocol['test_model_inference'] is False, 'The archived development protocol changed')
    rows = protocol['rows']
    stage = protocol['config']
    source = yaml.safe_load((ROOT / stage['source_config']).read_text(encoding='utf-8'))
    dataset = source['source']
    require(file_digest(ROOT / dataset['dataset_dir'] / dataset['manual_labels']) == protocol['label_sha256'],
            'The audited manual labels changed')
    for row in rows:
        path = ROOT / row['image_path']
        require(image_hashes(path) == (row['sha256'], row['pixel_sha256']), 'A development image changed')
        row['mask_path'] = (Path(dataset['dataset_dir']) / dataset['mask_dir'] / path.name).as_posix()
    known = {task: sum(row[task] >= 0 for row in rows) for task in source['tasks']}
    require(len(rows) == stage['development_count'] and known == stage['development_known'],
            'The phenotype development counts changed')
    evidence = {key: read(config[key]) for key in ('fixed_crop_report', 'roi_parent_report', 'roi_expanded_report')}
    fixed, parent, expanded = evidence.values()
    require(all(report['test_model_inference'] is False for report in evidence.values())
            and expanded['parent_report_sha256'] == file_digest(ROOT / config['roi_parent_report'])
            and fixed['audit'] == parent['audit'] == expanded['audit'], 'The development archives do not align')

    fixed_config = fixed['config']
    runtime = fixed_config['runtime']
    torch.set_num_threads(runtime['cpu_threads'])
    torch.set_num_interop_threads(runtime['interop_threads'])
    torch.set_float32_matmul_precision('highest')
    cpu = torch.device(runtime['device'])
    base = yaml.safe_load((ROOT / fixed_config['base_config']).read_text(encoding='utf-8'))
    prepare_dependencies(base)
    images = read_rgb(rows)
    classifier = parent['config']['classifier']
    original, preprocess, tasks, reference = load_selected(classifier, cpu, include_reference=True)
    require(reference['checkpoint_sha256'] == parent['initial_classifier_sha256']
            and reference['checkpoint_sha256'] == fixed['baseline'][classifier]['checkpoint_sha256'],
            'The original checkpoint changed')
    settings = base['classification']
    orig_metrics, orig_pred = evaluate(original, preprocess, tasks, rows, images, [None] * len(rows),
                                      'original', settings, cpu)
    verify_baseline(orig_metrics, reference, digest(sorted(row['sample_id'] for row in rows)))
    assert_reproduced('fixed original', orig_metrics, fixed['baseline'][classifier]['metrics'])
    print('Fixed original-image development baseline verified.', flush=True)

    def segment(item, device):
        name = item['model']
        path, sha, settings, epoch = verified_segmenter(item, fixed['audit'])
        model = build_segmenter(name, ROOT, settings, initialize=False)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        return development_masks(model.to(device).eval(), name, images, settings, device), sha, epoch, settings

    weights = group_weights(rows, settings['bootstrap_replicates'], stage['seed'])
    classes = {task: np.eye(len(spec['classes']), dtype=np.uint8) for task, spec in tasks.items()}

    def bootstrap(pred):
        return bootstrap_scores({task: classes[task][pred[task]] for task in tasks}, rows, tasks, weights)

    def effects(pred, metrics, controls):
        draws = bootstrap(pred)
        result = {}
        for name, (ref_pred, ref_metrics) in controls.items():
            paired = intervals(draws, bootstrap(ref_pred))
            values = {task: metrics[task]['macro_f1'] - ref_metrics[task]['macro_f1'] for task in tasks}
            result[name] = {key: {'delta': (sum(values.values()) / len(values) if key == 'mean' else values[key]),
                                  **paired[key]['macro_f1']} for key in ('mean', *tasks)}
        return result

    controls = {'fixed': (orig_pred, orig_metrics)}
    fixed_runs, roi_runs = {}, {}
    for item, record in zip(fixed_config['segmenters'], fixed['comparisons'], strict=True):
        name = item['model']
        masks, sha, epoch, seg = segment(item, cpu)
        require((sha, epoch, seg['epochs'], name) == (record['segmenter_sha256'], record['best_epoch'],
                record['training_epochs'], record['segmenter']), 'Fixed-crop configuration changed')
        metric, pred = evaluate(original, preprocess, tasks, rows, images, masks, 'masked_roi', settings, cpu)
        assert_reproduced(name + ' fixed crop', metric, record['metrics'])
        refs = reference_masks(rows, images, seg['preprocessing']['mask_threshold'])
        dice = []
        for predicted, ground_truth in zip(masks, refs, strict=True):
            a, b = np.asarray(predicted) > 0, np.asarray(ground_truth) > 0
            require(a.shape == b.shape and b.any(), 'A released development mask is empty or misaligned')
            dice.append(float(2 * np.count_nonzero(a & b) / (a.sum() + b.sum())))
        subsets = {}
        for task in tasks:
            labelled = [i for i, row in enumerate(rows) if row[task] >= 0]
            worsened = [i for i in labelled if orig_pred[task][i] == rows[i][task] != pred[task][i]]
            summary = lambda indices: {'n': len(indices), 'mean_dice': float(np.mean([dice[i] for i in indices])) if indices else None}
            subsets[task] = {'labelled': summary(labelled), 'correct_to_incorrect': summary(worsened)}
        fixed_runs[name] = {'segmenter_sha256': sha, 'epoch': epoch, 'training_epochs': seg['epochs'],
                            'effects': effects(pred, metric, controls), 'dice': subsets,
                            'image_space_dice': dice, 'predictions': pred}
        print(f'{name}: verified fixed-crop scores and same-image Dice.', flush=True)

    device = torch.device(stage['runtime']['device']) if torch.cuda.is_available() else cpu
    training = parent['config']['training']
    seed = str(parent['config']['seeds'][0])
    seg_report = parent['config']['segmentation_report']
    names = list(expanded['arms'])
    input_specs = [('original', 'original', names[1], config['roi_parent_report'], parent['arms']['original'][seed]),
                   ('roi_only', 'roi', names[1], config['roi_parent_report'], parent['arms']['roi'][seed]),
                   (names[1], 'dual', names[1], config['roi_parent_report'], parent['arms']['dual'][seed])]
    input_specs.extend((name, 'dual', name, config['roi_expanded_report'], expanded['arms'][name]['runs'][seed])
                       for name in names[2:])
    evaluated = {}
    for name, arm, segmenter, report, run in input_specs:
        try:
            checkpoint = (ROOT / report).parent / run['weight_file']
            require(file_digest(checkpoint) == run['weight_sha256'], 'ROI checkpoint changed')
            net = deepcopy(original)
            if arm == 'dual':
                net = DualViewClassifier(net, tasks, training['dual_view_initial_logit'])
            net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
            if arm == 'original':
                crop_images = images
            else:
                masks, _, _, _ = segment({'model': segmenter, 'report': seg_report}, device)
                crop_images = crops(images, masks, settings)
            views = cache_views(images, crop_images, preprocess['preprocessing'])
            metric, pred = score(net.to(device), arm, views, rows, tasks, preprocess['preprocessing'], training, device)
            assert_reproduced(name, metric, run['validation'])
            evaluated[name] = (pred, metric)
            roi_runs[name] = {'status': 'verified', 'seed': int(seed), 'epoch': run['epoch'],
                              'weight_sha256': run['weight_sha256'], 'predictions': pred}
            print(f'{name}: verified selected checkpoint at seed {seed}.', flush=True)
        except (OSError, RuntimeError, ValueError) as error:
            roi_runs[name] = {'status': 'unverified', 'reason': str(error)}
            print(f'{name}: {error}', flush=True)
        finally:
            if 'net' in locals():
                del net
            if 'views' in locals():
                del views
    if 'original' in evaluated:
        for name, (pred, metrics) in evaluated.items():
            if name != 'original':
                roi_runs[name]['effects'] = effects(pred, metrics, {'matched': evaluated['original'], **controls})

    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out, {'scope': 'verification_of_retained_development_checkpoints', 'training': False,
                      'test_model_inference': False, 'protocol_sha256': protocol_hash,
                      'source_sha256': {key: file_digest(ROOT / config[key]) for key in evidence},
                      'torch': str(torch.__version__), 'fixed_device': str(cpu), 'roi_device': str(device),
                      'bootstrap_seed': stage['seed'], 'requested_draws': len(weights), 'known': known,
                      'images': [{'sample_id': row['sample_id'], 'group_id': row['group_id'],
                                  'mask_sha256': file_digest(ROOT / row['mask_path']),
                                  'targets': {task: row[task] for task in tasks}} for row in rows],
                      'fixed_predictions': orig_pred, 'fixed_crop': fixed_runs, 'selected_seed_roi': roi_runs})
    print(out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/crop_review_verification.yaml')
    args = parser.parse_args()
    main(yaml.safe_load(args.config.read_text(encoding='utf-8')))
