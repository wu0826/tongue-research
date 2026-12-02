"""Score the locked ROI RSI and its paired original control on historical test."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_segmentation_roi_rsi import acceptance, crops, load_runtime, setup, with_sample_ids


def run(output, *, four_segmenters=False):
    development = output / 'development_methods.json'
    result = output / 'test_methods.json'
    report = json.loads(development.read_text(encoding='utf-8'))
    if report['status'] != 'development_complete' or report['test_model_inference']:
        raise ValueError('Development has not completed without test inference')
    plan, arms = report['config'], report['arms']
    if four_segmenters:
        from scripts.run_segmentation_roi_four_segmenters import comparison, select_segmenter

        protocol = report['protocol']
        order = [protocol['segmenter'], *plan['segmenters']]
        if len(order) != 4 or set(arms) != {'original', *order}:
            raise ValueError('The four-segmenter development comparison is incomplete')
        decisions = {name: dict(comparison(arms, name, protocol['seeds'], report['original_reference'], final=final)
                                for final in (True, False)) for name in order}
        if decisions != report['decisions']:
            raise ValueError('Recorded development comparisons differ from the training traces')
        winner = select_segmenter(decisions)
    else:
        winner = next((arm for arm in ('roi', 'dual') if arm in arms
                       and acceptance(arms, arm, plan['seeds'])['passed']), None)
    if winner != report['locked_arm']:
        raise ValueError('Candidate differs from the development-only selection')
    if winner is None:
        print('No candidate improved all four development tasks. Historical test remains sealed.')
        return
    if result.exists():
        raise FileExistsError(f'A historical test session already exists: {result}')

    config = {**protocol, 'segmenter': winner} if four_segmenters else plan
    device = load_runtime(config)
    import torch

    from datasets.tonguexpert import file_digest
    from datasets.tonguexpert_rsi import atomic_json, digest
    from scripts.evaluate_segmentation_rsi_test import paired_uncertainty
    from scripts.predict_selected import load_selected
    from scripts.run_segmentation_rsi import development_masks, read_rgb
    from scripts.validate_segmentation_rsi_baseline import verify_baseline
    from trainers.segmentation_roi_rsi import DualViewClassifier, cache_views, paired_deltas, score

    method_sha = file_digest(development)
    if report['config_sha256'] != digest(plan) or (ROOT / plan['output_dir']).resolve() != output:
        raise ValueError('The locked experiment configuration changed')
    base, _, _, labelled, audit, segmentation, segmenter, segmenter_info = setup(config)
    expected_segmenter = arms[winner]['segmenter'] if four_segmenters else report['segmenter']
    if audit != report['audit'] or segmenter_info != expected_segmenter:
        raise ValueError('The historical split or segmentation weights changed')
    parent_dir = ROOT / plan['parent_run'] if four_segmenters else output
    prior = report
    if four_segmenters:
        parent_path = parent_dir / 'development_methods.json'
        if file_digest(parent_path) != report['parent_report_sha256']:
            raise ValueError('The matched original development run changed')
        prior = json.loads(parent_path.read_text(encoding='utf-8'))
        if (protocol != prior['config'] or audit != prior['audit']
                or arms['original']['runs'] != prior['arms']['original']
                or arms[protocol['segmenter']]['runs'] != prior['arms']['dual']):
            raise ValueError('The paired development controls differ from the parent run')
    fixed, checkpoint, tasks, reference = load_selected(config['classifier'], include_reference=True)
    if reference['checkpoint_sha256'] != prior['initial_classifier_sha256']:
        raise ValueError('The original classifier weights changed')
    preprocessing, settings = checkpoint['preprocessing'], config['training']
    seed = config['seeds'][0]
    segmenter.to(device)

    def views(rows):
        images = read_rgb(rows)
        masks = development_masks(segmenter, config['segmenter'], images, segmentation, device)
        return (cache_views(images, crops(images, masks, base['classification']), preprocessing),
                sum(not mask.getbbox() for mask in masks))

    val_rows = with_sample_ids(labelled['val'])
    val_views, _ = views(val_rows)
    references = {'fixed_original': report['original_reference']}
    models = {'fixed_original': (fixed, 'original')}
    for arm in ('original', winner):
        runs = arms[arm]['runs'] if four_segmenters else arms[arm]
        record = runs[str(seed)]
        filename = 'dual_best.pt' if four_segmenters and arm == protocol['segmenter'] else f'{arm}_best.pt'
        root = parent_dir if four_segmenters and arm in ('original', protocol['segmenter']) else output
        path = root / filename
        if record['weight_file'] != path.name or file_digest(path) != record['weight_sha256']:
            raise ValueError(f'The locked {arm} classifier weights changed')
        model, _, _ = load_selected(config['classifier'])
        view = 'dual' if four_segmenters and arm == winner else arm
        if view == 'dual':
            model = DualViewClassifier(model, tasks, settings['dual_view_initial_logit'])
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        models[arm] = (model, view)
        references[arm] = record['validation']

    for name, (model, arm) in models.items():
        current, _ = score(model.to(device), arm, val_views, val_rows, tasks, preprocessing, settings, device)
        model.cpu()
        if name == 'fixed_original':
            verify_baseline(current, reference, digest(sorted(row['sample_id'] for row in val_rows)))
        if any(current[task]['confusion_matrix'] != references[name][task]['confusion_matrix'] for task in tasks):
            raise ValueError(f'The locked validation result could not be reproduced: {name}')

    test_rows = with_sample_ids(labelled['test'])
    if len(test_rows) != 159 or file_digest(development) != method_sha:
        raise ValueError('The historical test set or development method changed')
    evidence = {'status': 'started', 'development_sha256': method_sha, 'locked_arm': winner, 'seed': seed,
                'historical_test_membership_sha256': audit['historical_test_membership_sha256'],
                'labelled_images': len(test_rows), 'test_used_for_selection': False}
    with result.open('x', encoding='utf-8') as handle:
        json.dump(evidence, handle, indent=2)
    test_views, fallback_count = views(test_rows)
    metrics, predictions = {}, {}
    for name, (model, arm) in models.items():
        metrics[name], predictions[name] = score(model.to(device), arm, test_views, test_rows, tasks,
                                                preprocessing, settings, device)
        model.cpu()
    controls = ('fixed_original', 'original')
    deltas = {control: paired_deltas(metrics[winner], metrics[control]) for control in controls}
    intervals = {
        control: paired_uncertainty(test_rows, tasks, predictions[control], predictions[winner],
                                    metrics[control], metrics[winner], base['classification']['bootstrap_replicates'], seed)
        for control in controls
    }
    atomic_json(result, {**evidence, 'status': 'complete', 'mask_fallbacks': fallback_count, 'metrics': metrics,
                         'macro_f1_deltas': deltas, 'delta_uncertainty': intervals,
                         'all_four_improved': all(delta > 0 for row in deltas.values() for delta in row.values())})
    print(f'Locked historical test complete: {winner}; per-task Macro-F1 deltas: {deltas}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/segmentation_roi_rsi_v1')
    parser.add_argument('--four-segmenters', action='store_true')
    args = parser.parse_args()
    run(args.output.resolve(), four_segmenters=args.four_segmenters)


if __name__ == '__main__':
    main()
