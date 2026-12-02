"""Run the fixed-weight segmentation comparison on the historical development split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from PIL import Image, ImageFilter
import torch
from torchvision.transforms.functional import to_pil_image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.tonguexpert_rsi import digest
from datasets.transforms import build_basic_transform, restore_mask_to_original
from evaluators.probability_metrics import probability_metrics
from models.roi_emphasis import build_roi_emphasis_image
from scripts.audit_segmentation_rsi_inputs import recover_source
from scripts.predict_selected import load_selected
from trainers.segmentation_rsi import cache_samples, fit_segmenter, predict_mask_batch


def read_rgb(rows):
    images = []
    for row in rows:
        with Image.open(ROOT / row['image_path']) as image:
            images.append(image.convert('RGB'))
    return images


@torch.inference_mode()
def development_masks(model, name, images, settings, device):
    transform = build_basic_transform(settings, task='segmentation')
    masks = []
    batch_size = settings['batch_size']
    for start in range(0, len(images), batch_size):
        samples = [transform({'image': image}) for image in images[start:start + batch_size]]
        tensors = torch.stack([sample['image'] for sample in samples]).to(device)
        batch = predict_mask_batch(model, name, tensors, settings).cpu()
        for mask, sample in zip(batch, samples, strict=True):
            original = restore_mask_to_original(mask.to(torch.uint8), sample['spatial']).squeeze(0)
            masks.append(to_pil_image(original * 255, mode='L'))
    return masks


def roi_view(image, mask, variant, settings):
    if variant == 'original' or mask is None or not (bounds := mask.getbbox()):
        return image
    left, top, right, bottom = bounds
    if variant == 'preserve_edge':
        radius = max(1, round(min(right - left, bottom - top) * settings['edge_dilation_ratio']))
        mask = mask.filter(ImageFilter.MaxFilter(2 * radius + 1))
    if variant != 'bbox_roi':
        image = build_roi_emphasis_image(image, mask, background_color=settings['background_rgb'])
    if variant == 'masked_full':
        return image
    margin = settings['wide_roi_margin' if variant == 'wide_roi' else 'roi_margin']
    dx, dy = round((right - left) * margin), round((bottom - top) * margin)
    return image.crop((max(0, left - dx), max(0, top - dy),
                       min(image.width, right + dx), min(image.height, bottom + dy)))


@torch.inference_mode()
def evaluate(model, preprocessing, tasks, rows, images, masks, variant, settings, device):
    transform = build_basic_transform(preprocessing, task='classification')
    probabilities = {task: [] for task in tasks}
    batch_size = settings['batch_size']
    for start in range(0, len(images), batch_size):
        sequence = zip(images[start:start + batch_size], masks[start:start + batch_size], strict=True)
        batch = torch.stack([
            transform({'image': roi_view(image, mask, variant, settings)})['image']
            for image, mask in sequence
        ]).to(device)
        for task, logits in model(batch).items():
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f'Non-finite classification logits for {task}, batch starting at {start}')
            probabilities[task].extend(logits.float().softmax(1).cpu().tolist())

    result, predictions = {}, {}
    for task, definition in tasks.items():
        known = [(row[task], values) for row, values in zip(rows, probabilities[task], strict=True)
                 if row[task] >= 0]
        targets, values = zip(*known)
        if set(targets) != set(range(len(definition['classes']))):
            raise ValueError(f'{task} lacks a prespecified class on this split')
        result[task] = probability_metrics(targets, values, definition['classes'])
        predictions[task] = [max(range(len(p)), key=p.__getitem__) for p in probabilities[task]]
    return result, predictions


def compare(classifier, segmenter, variant, metrics, baseline, masks):
    deltas = {task: result['macro_f1'] - baseline[task]['macro_f1'] for task, result in metrics.items()}
    return {'classifier': classifier, 'segmenter': segmenter, 'input': variant, 'metrics': metrics,
            'macro_f1_deltas': deltas, 'minimum_delta': min(deltas.values()),
            'mean_delta': sum(deltas.values()) / len(deltas),
            'mask_fallbacks': sum(not mask.getbbox() for mask in masks)}


def rank(proposal):
    return (-proposal['minimum_delta'], -proposal['mean_delta'],
            proposal['segmenter'], proposal['classifier'], proposal['input'])


def diagnose(parent, rows, original_predictions, segmented_predictions, masks):
    task = min(parent['macro_f1_deltas'], key=parent['macro_f1_deltas'].__getitem__)
    worse, better, edge_loss, crop_loss = 0, 0, 0, 0
    for row, original, segmented, mask in zip(
        rows, original_predictions[task], segmented_predictions[task], masks, strict=True
    ):
        target = row[task]
        if target < 0 or original == segmented:
            continue
        better += segmented == target
        if original != target:
            continue
        worse += 1
        # Published masks are used only to diagnose geometry on the development split.
        with Image.open(ROOT / row['mask_path']) as handle:
            reference = handle.convert('L').point(lambda value: 255 if value >= 128 else 0)
        bounds, reference_bounds = mask.getbbox(), reference.getbbox()
        if bounds and reference_bounds:
            left, top, right, bottom = bounds
            rleft, rtop, rright, rbottom = reference_bounds
            edge_loss += left > rleft or right < rright
            crop_loss += top > rtop or bottom < rbottom
    return {'weakest_task': task, 'correct_to_wrong': worse, 'wrong_to_correct': better,
            'loss_cases_with_narrower_sides': edge_loss, 'loss_cases_with_shorter_height': crop_loss,
            'reference_mask': 'TonguExpert released, not independent manual contours'}


def proposals(diagnosis):
    if not diagnosis['correct_to_wrong']:
        return {}
    methods = {
        'bbox_roi': ('background contribution within the identical box',
                     'https://journals.sagepub.com/doi/full/10.1177/20552076251343696'),
        'masked_full': ('crop and scale contribution under the same background suppression',
                        'https://arxiv.org/html/2607.28148'),
    }
    if diagnosis['loss_cases_with_shorter_height'] or diagnosis['loss_cases_with_narrower_sides']:
        methods['wide_roi'] = ('additional spatial context around an undersized box',
                               'https://arxiv.org/html/2607.28148')
    if diagnosis['loss_cases_with_narrower_sides']:
        methods['preserve_edge'] = ('retaining lateral contour pixels',
                                    'https://pmc.ncbi.nlm.nih.gov/articles/PMC12209108/')
    return methods


def prepare_dependencies(settings):
    sys.path.insert(0, str(ROOT / settings['local_dependencies']))
    scratch = ROOT / settings['scratch_directory']
    (scratch / 'Ultralytics').mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(scratch)
    os.environ['YOLO_AUTOINSTALL'] = 'false'


def run(config, output):
    if not torch.cuda.is_available():
        raise RuntimeError('The full four-segmenter training run requires CUDA')
    if output.exists():
        raise FileExistsError(f'An experiment record already exists at {output}')
    prepare_dependencies(config)
    source_config = yaml.safe_load((ROOT / config['source_config']).read_text(encoding='utf-8'))
    if config['split'] != 'historical_tonguexpert_holdout':
        raise ValueError('Expected the verified historical holdout')
    splits, labelled, audit = recover_source(ROOT, source_config)
    del splits['test'], labelled['test']
    print('Verified historical split. Training segmenters on historical train only.', flush=True)

    device = torch.device('cuda')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    seg, cls = config['segmentation'], config['classification']
    train = cache_samples(ROOT, splits['train'], seg)
    validate = cache_samples(ROOT, splits['val'], seg)
    rows = labelled['val']
    images = read_rgb(rows)
    empty_masks = [None] * len(rows)
    results, segmenters, masks_by_segmenter, states = [], {}, {}, {}
    for name in seg['models']:
        model, segmenters[name] = fit_segmenter(ROOT, name, train, validate, seg, config['seed'], device)
        masks_by_segmenter[name] = development_masks(model, name, images, seg, device)
        states[name] = model.cpu().state_dict()
        del model
    del train, validate

    baselines, original_predictions, masked_predictions = {}, {}, {}
    for classifier in source_config['models']:
        model, preprocessing, tasks = load_selected(classifier, device)
        baselines[classifier], original_predictions[classifier] = evaluate(
            model, preprocessing, tasks, rows, images, empty_masks, 'original', cls, device
        )
        for segmenter, masks in masks_by_segmenter.items():
            metrics, masked_predictions[classifier, segmenter] = evaluate(
                model, preprocessing, tasks, rows, images, masks, 'masked_roi', cls, device
            )
            results.append(compare(classifier, segmenter, 'masked_roi', metrics, baselines[classifier], masks))
        del model
    ordered = sorted(results, key=rank)
    parents = [ordered[0]]
    yolo = next(row for row in ordered if row['segmenter'] == 'yolo11s_seg')
    if yolo is not parents[0]:
        parents.append(yolo)
    for parent in parents:
        classifier, segmenter = parent['classifier'], parent['segmenter']
        masks = masks_by_segmenter[segmenter]
        diagnosis = diagnose(parent, rows, original_predictions[classifier],
                             masked_predictions[classifier, segmenter], masks)
        methods = proposals(diagnosis)
        if not methods:
            continue
        model, preprocessing, tasks = load_selected(classifier, device)
        for variant, (hypothesis, source_url) in methods.items():
            metrics, _ = evaluate(model, preprocessing, tasks, rows, images, masks, variant, cls, device)
            result = compare(classifier, segmenter, variant, metrics, baselines[classifier], masks)
            result['diagnosis'] = diagnosis
            result['hypothesis'] = hypothesis
            result['evidence_url'] = source_url
            result['improves_weakest_over_parent'] = (
                result['macro_f1_deltas'][diagnosis['weakest_task']] > parent['macro_f1_deltas'][diagnosis['weakest_task']]
            )
            result['preserves_positive_parent_tasks'] = all(
                delta <= 0 or result['macro_f1_deltas'][task] > 0
                for task, delta in parent['macro_f1_deltas'].items()
            )
            results.append(result)
        del model

    eligible = [row for row in results if row.get('improves_weakest_over_parent', True)
                and row.get('preserves_positive_parent_tasks', True)]
    chosen = min(eligible, key=rank)
    output.mkdir(parents=True, exist_ok=False)
    weight_path = output / 'best_segmenter.pt'
    torch.save(states[chosen['segmenter']], weight_path)
    with weight_path.open('rb') as handle:
        weight_digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    record = {'config': config, 'config_sha256': digest(config), 'audit': audit,
              'segmentation': segmenters, 'original_baselines': baselines, 'comparisons': results,
              'best_development_candidate': chosen, 'segmenter_sha256': weight_digest,
              'all_four_improved_on_development': chosen['minimum_delta'] > 0, 'test_model_inference': False}
    (output / 'development_methods.json').write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'best': {key: chosen[key] for key in ('classifier', 'segmenter', 'input', 'macro_f1_deltas')},
                      'test_model_inference': False, 'output': str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/segmentation_rsi_v1.yaml')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/segmentation_rsi_v1')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    run(config, args.output)


if __name__ == '__main__':
    main()
