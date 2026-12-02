"""Compare crop margins or segmenters on development with a frozen dual-view classifier."""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_segmentation_roi_rsi import load_runtime, setup, with_sample_ids


def crop_with_margin(image, mask, x_margin, y_margin):
    if not (box := mask.getbbox()):
        return image
    left, top, right, bottom = box
    dx = round((right - left) * x_margin)
    dy = round((bottom - top) * y_margin)
    return image.crop((max(0, left - dx), max(0, top - dy),
                       min(image.width, right + dx), min(image.height, bottom + dy)))


def reference_masks(rows, images, threshold):
    masks = []
    for row, image in zip(rows, images, strict=True):
        with Image.open(ROOT / row['mask_path']) as handle:
            mask = handle.convert('L')
        if mask.size != image.size:
            mask = mask.resize(image.size, resample=Image.Resampling.NEAREST)
        masks.append(mask.point(lambda value: 255 if value >= threshold else 0))
    return masks


def assert_reproduced(label, current, expected):
    if set(current) != set(expected) or any(
        row['confusion_matrix'] != expected[task]['confusion_matrix'] for task, row in current.items()
    ):
        raise ValueError(f'Development confusion matrices changed: {label}')


def run(config):
    output = ROOT / config['output_dir']
    if output.exists():
        raise FileExistsError(output)
    parent_dir = ROOT / config['parent_run']
    raw_report = (parent_dir / 'development_methods.json').read_bytes()
    parent = json.loads(raw_report)
    parent_config = parent['config']
    if parent['status'] != 'development_complete' or parent['test_model_inference']:
        raise ValueError('Expected a completed development-only parent run')
    if config['seed'] != parent_config['seeds'][0]:
        raise ValueError('Expected the predesignated retained seed')
    for margins in config['variants'].values():
        if set(margins) != {'x_margin', 'y_margin'} or any(not 0 <= value <= .5 for value in margins.values()):
            raise ValueError('Invalid crop margins')
    alternate_segmenters = config.get('alternate_segmenters', [])
    names = [parent_config['segmenter'], *alternate_segmenters, *config['variants'], 'reference_mask']
    if len(set(names)) != len(names):
        raise ValueError('Duplicate comparison name')

    device = load_runtime(parent_config)
    import hashlib
    import torch

    from datasets.tonguexpert import file_digest
    from datasets.tonguexpert_rsi import atomic_json, digest
    from scripts.evaluate_segmentation_rsi_test import paired_uncertainty
    from scripts.predict_selected import load_selected
    from scripts.run_segmentation_rsi import development_masks, read_rgb
    from scripts.validate_segmentation_rsi_baseline import verified_segmenter
    from trainers.segmentation_rsi import build_segmenter
    from trainers.segmentation_roi_rsi import DualViewClassifier, cache_views, paired_deltas, score

    base, _, _, labelled, audit, segmentation, segmenter, segmenter_info = setup(parent_config)
    if audit != parent['audit'] or segmenter_info != parent['segmenter']:
        raise ValueError('Data audit or segmenter differs from the parent run')
    if digest(parent_config) != parent['config_sha256']:
        raise ValueError('Parent settings changed')
    rows = with_sample_ids(labelled['val'])
    del labelled
    if len(rows) != parent['development']['validation_images']:
        raise ValueError('Development set size differs from the parent run')
    images = read_rgb(rows)
    predicted_masks = development_masks(segmenter.to(device), parent_config['segmenter'], images, segmentation, device)
    del segmenter
    fixed, checkpoint, tasks, original_info = load_selected(parent_config['classifier'], include_reference=True)
    if original_info['checkpoint_sha256'] != parent['initial_classifier_sha256']:
        raise ValueError('Fixed original weights changed')
    preprocessing, settings = checkpoint['preprocessing'], parent_config['training']
    seed = str(config['seed'])
    value = base['classification']['roi_margin']
    baseline_margins = {'x_margin': value, 'y_margin': value}

    def prepared(masks, margins):
        crops = [crop_with_margin(image, mask, **margins) for image, mask in zip(images, masks, strict=True)]
        return cache_views(images, crops, preprocessing)

    def retained(arm):
        record = parent['arms'][arm][seed]
        path = parent_dir / record['weight_file']
        if file_digest(path) != record['weight_sha256']:
            raise ValueError(f'Retained {arm} weights changed')
        model, _, _ = load_selected(parent_config['classifier'])
        if arm == 'dual':
            model = DualViewClassifier(model, tasks, settings['dual_view_initial_logit'])
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        return model.to(device).eval()

    baseline_views = prepared(predicted_masks, baseline_margins)
    fixed.to(device)
    fixed_metrics, _ = score(fixed, 'original', baseline_views, rows, tasks, preprocessing, settings, device)
    assert_reproduced('fixed original', fixed_metrics, parent['original_reference'])
    del fixed
    original = retained('original')
    original_metrics, _ = score(original, 'original', baseline_views, rows, tasks, preprocessing, settings, device)
    assert_reproduced('original fine-tuned', original_metrics, parent['arms']['original'][seed]['validation'])
    del original
    dual = retained('dual')
    prior_metrics, prior_predictions = score(dual, 'dual', baseline_views, rows, tasks, preprocessing, settings, device)
    assert_reproduced('dual baseline', prior_metrics, parent['arms']['dual'][seed]['validation'])
    del baseline_views
    print('Reproduced all three development baselines.', flush=True)

    result = {
        'status': 'complete', 'scope': 'single_seed_development_inference', 'test_model_inference': False,
        'config': config, 'config_sha256': digest(config), 'parent_report_sha256': hashlib.sha256(raw_report).hexdigest(),
        'classifier': parent_config['classifier'], 'segmenter': parent_config['segmenter'],
        'segmenter_info': segmenter_info, 'validation_images': len(rows),
        'validation_id_sha256': digest(sorted(row['sample_id'] for row in rows)),
        'predicted_mask_fallbacks': sum(not mask.getbbox() for mask in predicted_masks),
        'weights_sha256': {'fixed_original': original_info['checkpoint_sha256'], **{
            arm: parent['arms'][arm][seed]['weight_sha256'] for arm in ('original', 'dual')
        }},
        'baselines': {'fixed_original': fixed_metrics, 'original': original_metrics, 'dual': prior_metrics},
        'dual_baseline_margins': baseline_margins,
        'proposals': {},
    }
    def variants():
        for name, margins in config['variants'].items():
            yield name, predicted_masks, margins, parent_config['segmenter'], segmenter_info
        if config.get('reference_mask', True):
            masks = reference_masks(rows, images, segmentation['preprocessing']['mask_threshold'])
            if any(not mask.getbbox() for mask in masks):
                raise ValueError('Reference-mask comparison requires a nonempty mask for each image')
            yield 'reference_mask', masks, baseline_margins, None, None
        for name in alternate_segmenters:
            path, sha, settings, epoch = verified_segmenter(
                {'model': name, 'report': parent_config['segmentation_report']}, audit)
            if settings != segmentation:
                raise ValueError('Segmentation settings differ from the parent run')
            model = build_segmenter(name, ROOT, settings, initialize=False)
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
            masks = development_masks(model.to(device).eval(), name, images, settings, device)
            del model
            yield name, masks, baseline_margins, name, {'sha256': sha, 'epoch': epoch}

    for name, masks, margins, segmenter_name, weight_info in variants():
        metrics, predictions = score(dual, 'dual', prepared(masks, margins), rows, tasks, preprocessing, settings, device)
        deltas = {control: paired_deltas(metrics, values) for control, values in result['baselines'].items()}
        uncertainty = paired_uncertainty(rows, tasks, prior_predictions, predictions, prior_metrics, metrics,
                                         base['classification']['bootstrap_replicates'], config['seed'])
        flips = {}
        for task in tasks:
            pairs = [(left == row[task], right == row[task]) for row, left, right in
                     zip(rows, prior_predictions[task], predictions[task], strict=True) if row[task] >= 0]
            flips[task] = {'wrong_to_correct': pairs.count((False, True)),
                           'correct_to_wrong': pairs.count((True, False))}
        result['proposals'][name] = {'margins': margins, 'reference_mask_diagnostic': segmenter_name is None,
                                     'segmenter': segmenter_name, 'segmenter_info': weight_info,
                                     'mask_fallbacks': sum(not mask.getbbox() for mask in masks),
                                     'metrics': metrics, 'macro_f1_deltas': deltas, 'paired_ci_vs_dual': uncertainty,
                                     'paired_flips_vs_dual': flips}
        print(name, deltas, flush=True)

    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / 'development_methods.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/segmentation_roi_margin_rsi_v1.yaml')
    run(yaml.safe_load(parser.parse_args().config.read_text(encoding='utf-8')))


if __name__ == '__main__':
    main()
