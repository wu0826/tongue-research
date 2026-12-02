"""Evaluate the locked RSI candidate once on the reconstructed historical test."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.tonguexpert import file_digest
from datasets.tonguexpert_rsi import digest
from scripts.audit_segmentation_rsi_inputs import recover_source
from scripts.predict_selected import load_selected
from scripts.run_segmentation_rsi import development_masks, evaluate, prepare_dependencies, rank, read_rgb
from trainers.segmentation_rsi import build_segmenter


def lock_candidate(record, weight_path):
    config = record['config']
    if record['config_sha256'] != digest(config):
        raise ValueError('Development config changed')
    eligible = [row for row in record['comparisons'] if row.get('improves_weakest_over_parent', True)
                and row.get('preserves_positive_parent_tasks', True)]
    chosen = min(eligible, key=rank)
    if chosen != record['best_development_candidate']:
        raise ValueError('Candidate does not match the development-only selection')
    if set(chosen['macro_f1_deltas']) != {'coating_color', 'body_color', 'fissure', 'toothmark'}:
        raise ValueError('The selection is missing an expected classification task')
    if not all(delta > 0 for delta in chosen['macro_f1_deltas'].values()):
        raise ValueError('The candidate has not improved all four tasks on development')
    if file_digest(weight_path) != record['segmenter_sha256']:
        raise ValueError('The selected segmentation weights changed')
    return chosen


def macro_f1(targets, predictions, count):
    confusion = np.bincount(count * targets + predictions, minlength=count**2).reshape(count, count)
    denominator = confusion.sum(0) + confusion.sum(1)
    return float(np.mean(2 * np.diag(confusion) / denominator))


def paired_uncertainty(rows, tasks, original, segmented, base_metrics, changed_metrics, count, seed):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['group_id']].append(index)
    members = list(groups.values())
    generator = np.random.default_rng(seed)
    outcomes = {task: [] for task in tasks}
    source = {
        task: (np.array([row[task] for row in rows]), np.asarray(original[task]),
               np.asarray(segmented[task]), len(spec['classes']))
        for task, spec in tasks.items()
    }
    for task, (truth, left, right, classes) in source.items():
        known = truth >= 0
        for predictions, reference in ((left, base_metrics), (right, changed_metrics)):
            if not np.isclose(macro_f1(truth[known], predictions[known], classes), reference[task]['macro_f1']):
                raise ValueError(f'Independent Macro-F1 computation disagrees for {task}')
    for _ in range(count):
        drawn = np.concatenate([members[index] for index in generator.integers(len(members), size=len(members))])
        for task, (truth, left, right, classes) in source.items():
            eligible = drawn[truth[drawn] >= 0]
            if len(np.unique(truth[eligible])) == classes:
                outcomes[task].append(macro_f1(truth[eligible], right[eligible], classes)
                                      - macro_f1(truth[eligible], left[eligible], classes))
    return {
        task: {'valid_replicates': len(values), 'ci95': np.quantile(values, [0.025, 0.975]).tolist() if values else None}
        for task, values in outcomes.items()
    }


def run(output):
    development_path = output / 'development_methods.json'
    weight_path = output / 'best_segmenter.pt'
    result_path = output / 'test_methods.json'
    if result_path.exists():
        raise FileExistsError('The historical test already has a result for this run')
    method_digest = file_digest(development_path)
    record = json.loads(development_path.read_text(encoding='utf-8'))
    candidate = lock_candidate(record, weight_path)
    config = record['config']
    prepare_dependencies(config)
    source_config = yaml.safe_load((ROOT / config['source_config']).read_text(encoding='utf-8'))
    _, labelled, audit = recover_source(ROOT, source_config)
    if audit != record['audit'] or len(labelled['test']) != 159 or file_digest(development_path) != method_digest:
        raise ValueError('The reconstructed split, label file or development method changed')

    torch.set_num_threads(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seg, cls = config['segmentation'], config['classification']
    name = candidate['segmenter']
    segmenter = build_segmenter(name, ROOT, seg, initialize=False)
    segmenter.load_state_dict(torch.load(weight_path, map_location='cpu', weights_only=True), strict=True)
    segmenter.to(device).eval()
    classifier, preprocessing, tasks = load_selected(candidate['classifier'], device)
    rows = labelled['test']
    images = read_rgb(rows)
    masks = development_masks(segmenter, name, images, seg, device)
    original, base = evaluate(classifier, preprocessing, tasks, rows, images,
                              [None] * len(rows), 'original', cls, device)
    segmented, changed = evaluate(classifier, preprocessing, tasks, rows, images,
                                  masks, candidate['input'], cls, device)
    uncertainty = paired_uncertainty(rows, tasks, base, changed, original, segmented,
                                    cls['bootstrap_replicates'], config['seed'])
    deltas = {task: segmented[task]['macro_f1'] - original[task]['macro_f1'] for task in tasks}
    result = {'development_method_sha256': method_digest, 'segmenter_sha256': record['segmenter_sha256'],
              'historical_test_membership_sha256': audit['historical_test_membership_sha256'],
              'split': 'reused_historical_test', 'manually_labelled_images': len(rows),
              'independent_subject_identity_verified': False,
              'bootstrap_unit': 'image duplicate group', 'all_four_improved': all(v > 0 for v in deltas.values()),
              'original': original, 'segmented': segmented, 'macro_f1_deltas': deltas,
              'uncertainty': uncertainty, 'empty_mask_fallbacks': sum(not mask.getbbox() for mask in masks)}
    with result_path.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps({'macro_f1_deltas': deltas, 'all_four_improved': result['all_four_improved']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/segmentation_rsi_v1')
    run(parser.parse_args().output)


if __name__ == '__main__':
    main()
