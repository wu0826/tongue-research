"""Develop a frozen-member ensemble, then evaluate one locked rule on a fresh holdout."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def development_rows(config, source, evidence):
    import csv

    from datasets.splits import image_hashes
    from datasets.tonguexpert_rsi import class_counts, digest

    settings = source['source']
    base = ROOT / settings['dataset_dir']
    label_file = base / settings['manual_labels']
    label_sha = sha256(label_file)
    require(label_sha == evidence['audit']['manual_label_sha256'], 'Released manual labels changed')
    with label_file.open(encoding='utf-8-sig', newline='') as file:
        labels = list(csv.DictReader(file, delimiter='\t'))
    manual = {row['SID']: row for row in labels}
    require(len(manual) == len(labels), 'Duplicate label IDs')
    rows = []
    for case in evidence['cases']:
        sid = case['sid']
        require(Path(sid).name == sid and sid in manual, 'Invalid development sample ID')
        path = base / settings['raw_dir'] / (sid + '.jpg')
        require(image_hashes(path) == (case['sha256'], case['pixel_sha256']), f'Image changed: {sid}')
        targets = {}
        for task, spec in source['tasks'].items():
            label = manual[sid][spec['column']]
            targets[task] = -100 if label == settings['missing_label'] else spec['classes'].index(label)
        rows.append({'sample_id': 'tonguexpert:' + sid, 'group_id': case['group_id'],
                     'image_path': path.relative_to(ROOT).as_posix(), 'sha256': case['sha256'],
                     'pixel_sha256': case['pixel_sha256'], **targets})
    ids = sorted(row['sample_id'] for row in rows)
    require(len(ids) == len(set(ids)) == config['development_count']
            and digest(ids) == evidence['validation_id_sha256'], 'Development sample membership differs')
    counts = class_counts(rows, source['tasks'])
    require({task: sum(values) for task, values in counts.items()} == config['development_known'],
            'Known manual-label counts differ from the protocol')
    return rows, label_sha


def load_protocol(config_path):
    from datasets.tonguexpert_rsi import read_json

    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    source = yaml.safe_load((ROOT / config['source_config']).read_text(encoding='utf-8'))
    manifest_path = ROOT / config['checkpoint_manifest']
    manifest = read_json(manifest_path)
    # The retained-model loader resolves this canonical manifest internally.
    require(manifest_path.resolve() == (ROOT / 'checkpoints/manifest.json').resolve(), 'Unexpected model manifest')
    members = {row['model']: row for row in manifest['checkpoints']}
    require(len(members) == len(manifest['checkpoints']) == len(config['members']) == 4
            and set(config['members']) == set(members) and config['baseline'] == manifest['primary_model'],
            'Expected exactly the four retained checkpoints and the fixed baseline')
    for name, member in members.items():
        require(member['seed'] == config['seed'] == 42 and member['epoch'] == 100
                and sha256(ROOT / member['file']) == member['sha256'], f'Checkpoint changed: {name}')
    evidence_file = ROOT / config['development_evidence']
    evidence_sha = sha256(evidence_file)
    require(evidence_sha == config['development_evidence_sha256'], 'Development provenance record changed')
    evidence = read_json(evidence_file)
    require(evidence['status'] == 'complete' and evidence['test_model_inference'] is False,
            'Expected the audited development record')
    source_sha = sha256(ROOT / config['source_config'])
    require(source_sha == evidence['input_reports_sha256'][config['source_config']], 'Source task config changed')
    identity = {'config_sha256': sha256(config_path), 'source_config_sha256': source_sha,
                'manifest_sha256': sha256(manifest_path), 'development_evidence_sha256': evidence_sha,
                'checkpoint_sha256': {name: members[name]['sha256'] for name in config['members']}}
    return config, source, evidence, identity


def runtime(settings):
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = str(settings['cpu_threads'])
    import torch

    torch.set_num_threads(settings['cpu_threads'])
    torch.set_num_interop_threads(settings['interop_threads'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(settings['device'])
    require(device.type == 'cuda' and torch.cuda.is_available(), 'CUDA is required for the verified FP32 path')
    require(settings['normalization'] == 'cuda_from_uint8', 'Expected verified CUDA normalization')
    return torch, device


def member_predictions(config, rows, tasks, identity, directory, *, development):
    import numpy as np
    from PIL import Image

    from datasets.tonguexpert_rsi import atomic_json, digest, read_json
    from datasets.transforms import build_basic_transform
    from scripts.predict_selected import load_selected

    settings = config['runtime']
    torch, device = runtime(settings)
    ids = [row['sample_id'] for row in rows]
    cohort = digest(sorted(ids))
    common = {'protocol': identity, 'rows_sha256': digest(rows), 'sample_ids': ids,
              'tasks': tasks, 'runtime': settings, 'torch': str(torch.__version__)}
    matrices, records = {task: [] for task in tasks}, {}
    for name in config['members']:
        cache = directory / f'{name}.json'
        expected = {**common, 'member': name}
        if cache.exists():
            payload = read_json(cache)
            require(payload['identity'] == expected and payload['body_sha256'] == digest(payload['body']),
                    f'Invalid probability cache: {name}')
            body = payload['body']
            print(f'Loaded frozen member cache: {name}', flush=True)
        else:
            model, checkpoint, observed_tasks, reference = load_selected(name, device, include_reference=True)
            require(observed_tasks == tasks and reference['checkpoint_sha256'] == identity['checkpoint_sha256'][name],
                    f'Task or checkpoint identity differs: {name}')
            if development:
                require(reference['validation']['exposure_sha256'] == cohort, f'Development split differs: {name}')
            preprocess = checkpoint['preprocessing']
            transform = build_basic_transform({'preprocessing': {**preprocess, 'normalize': False}},
                                              training=False, task='classification')
            mean = torch.as_tensor(preprocess['mean'], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.as_tensor(preprocess['std'], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            result = {task: [] for task in tasks}
            with torch.inference_mode():
                for start in range(0, len(rows), settings['batch_size']):
                    samples = []
                    for row in rows[start:start + settings['batch_size']]:
                        with Image.open(ROOT / row['image_path']) as image:
                            pixels = transform({'image': image.convert('RGB')})['image']
                            samples.append(pixels.mul(255).round().to(torch.uint8))
                    # Match the verified ROI runner's original-view normalization on CUDA.
                    inputs = torch.stack(samples).contiguous().to(device=device, dtype=torch.float32).div_(255)
                    if preprocess['normalize']:
                        inputs.sub_(mean).div_(std)
                    outputs = model(inputs)
                    require(set(outputs) == set(tasks), f'Model output task set differs: {name}')
                    for task, spec in tasks.items():
                        logits = outputs[task].float()
                        require(logits.shape == (len(samples), len(spec['classes'])) and torch.isfinite(logits).all(),
                                f'Invalid logits: {name}/{task}, offset {start}')
                        result[task].extend(logits.softmax(1).cpu().tolist())
            body = {'preprocessing': preprocess, 'reference': reference, 'probabilities': result}
            atomic_json(cache, {'identity': expected, 'body': body, 'body_sha256': digest(body)})
            print(f'Cached frozen member probabilities: {name} ({len(rows)} images)', flush=True)
            del model
        require(body['reference']['checkpoint_sha256'] == identity['checkpoint_sha256'][name]
                and (not development or body['reference']['validation']['exposure_sha256'] == cohort)
                and set(body['probabilities']) == set(tasks), f'Cache provenance differs: {name}')
        records[name] = {'sha256': sha256(cache), 'preprocessing': body['preprocessing'], 'reference': body['reference']}
        for task, spec in tasks.items():
            values = np.asarray(body['probabilities'][task], dtype=np.float64)
            require(values.shape == (len(rows), len(spec['classes'])) and np.isfinite(values).all()
                    and (values >= 0).all() and np.allclose(values.sum(1), 1, atol=1e-6, rtol=0),
                    f'Invalid probabilities: {name}/{task}')
            matrices[task].append(values)
    return {task: np.stack(values, axis=1) for task, values in matrices.items()}, records


def prediction_rows(rows, tasks, schemes):
    return [{'sample_id': row['sample_id'], 'group_id': row['group_id'], 'fold': row.get('fold'),
             'targets': {task: row[task] for task in tasks},
             'probabilities': {key: {task: prob[task][index].tolist() for task in tasks}
                               for key, prob in schemes.items()}} for index, row in enumerate(rows)]


def develop(config, source, evidence, identity, output):
    import numpy as np

    from datasets.tonguexpert_rsi import atomic_json, class_counts, digest, grouped_folds, read_json
    from evaluators.tonguexpert_ensemble import bootstrap_scores, decision, fit_shared, fuse, group_weights, intervals, metrics_for
    from scripts.validate_segmentation_rsi_baseline import verify_baseline

    tasks, members = source['tasks'], config['members']
    rows, label_sha = development_rows(config, source, evidence)
    rows = grouped_folds(rows, tasks, config['folds'], config['seed'])
    protocol = {'schema': 1, 'identity': identity, 'config': config, 'label_sha256': label_sha, 'rows': rows,
                'scope': 'fusion_layer_development_on_previous_member_selection_cohort', 'test_model_inference': False}
    protocol_path = output / 'protocol.json'
    if protocol_path.exists():
        require(read_json(protocol_path) == protocol, 'Frozen development protocol changed')
    else:
        atomic_json(protocol_path, protocol)
    print(f'Protocol frozen. Development images: {len(rows)}. No holdout inference.', flush=True)
    probability, records = member_predictions(config, rows, tasks, identity, output / 'member_cache', development=True)
    uniform = [1 / len(members)] * len(members)
    baseline_index = members.index(config['baseline'])
    schemes = {'baseline': {task: values[:, baseline_index, :] for task, values in probability.items()},
               'equal': fuse(probability, uniform), 'shared': {task: np.zeros_like(values[:, 0])
                                                               for task, values in probability.items()}}
    folds = []
    assignments = np.array([row['fold'] for row in rows])
    for fold in range(config['folds']):
        fit_mask, validation = assignments != fold, assignments == fold
        fit_rows = [row for row in rows if row['fold'] != fold]
        held_rows = [row for row in rows if row['fold'] == fold]
        fit = fit_shared({task: values[fit_mask] for task, values in probability.items()}, fit_rows, config['solver'])
        held_predictions = fuse({task: values[validation] for task, values in probability.items()}, fit['weights'])
        for task, values in held_predictions.items():
            schemes['shared'][task][validation] = values
        folds.append({'fold': fold, **fit, 'fit_images': len(fit_rows), 'held_images': len(held_rows),
                      'fit_class_counts': class_counts(fit_rows, tasks), 'held_class_counts': class_counts(held_rows, tasks),
                      'held_metrics': metrics_for(held_predictions, held_rows, tasks)})
        print(f'Fusion fit {fold + 1}/{config["folds"]}: {fit["weights"]}', flush=True)
    metrics = {key: metrics_for(values, rows, tasks) for key, values in schemes.items()}
    verify_baseline(metrics['baseline']['tasks'], records[config['baseline']]['reference'],
                    digest(sorted(row['sample_id'] for row in rows)))
    selection = decision(metrics, config['selection'])
    weights = group_weights(rows, config['bootstrap_replicates'], config['seed'])
    bootstrap = {name: bootstrap_scores(values, rows, tasks, weights) for name, values in schemes.items()}
    paired = {variant: intervals(bootstrap[variant], bootstrap[control])
              for variant, control in (('equal', 'baseline'), ('shared', 'baseline'))}
    paired['shared_vs_equal'] = intervals(bootstrap['shared'], bootstrap['equal'])
    flips = {}
    for task in tasks:
        target = np.array([row[task] for row in rows])
        known = target >= 0
        original = schemes['baseline'][task].argmax(1)[known] == target[known]
        task_flips = {}
        for name in ('equal', 'shared'):
            changed = schemes[name][task].argmax(1)[known] == target[known]
            task_flips[name] = {'wrong_to_correct': int((~original & changed).sum()),
                                'correct_to_wrong': int((original & ~changed).sum())}
        correct = probability[task][known].argmax(2) == target[known, None]
        task_flips['all_members_wrong'] = int((~correct.any(1)).sum())
        flips[task] = task_flips

    selected = selection['selected']
    final_fit = fit_shared(probability, rows, config['solver']) if selected == 'shared' else None
    locked_weights = final_fit['weights'] if final_fit else uniform if selected == 'equal' else None
    locked = {'selected': selected, 'weights': locked_weights, 'members': members, 'identity': identity,
              'protocol_sha256': sha256(protocol_path), 'final_fit': final_fit, 'test_used_for_selection': False}
    preds = output / 'development_predictions.json'
    atomic_json(preds, prediction_rows(rows, tasks, schemes))
    result = {'status': 'development_complete', **protocol, 'member_cache': records, 'folds': folds,
              'metrics': metrics, 'paired': paired, 'flips': flips, 'selection': selection,
              'locked_weights': locked_weights, 'final_fit': final_fit,
              'development_predictions_sha256': sha256(preds)}
    report = output / 'development_methods.json'
    atomic_json(report, result)
    atomic_json(output / 'final_selection.json', {**locked, 'report_sha256': sha256(report)})
    print('Development complete. Locked ensemble: ' + str(selected), flush=True)


def sealed_test(config, source, identity, output, manifest_path, manifest_sha, *, review_plan_path=None,
                review_plan_sha=None):
    """Score a separately audited manifest after the development rule has been locked."""
    from datasets.splits import image_hashes
    from datasets.tonguexpert_rsi import atomic_json, class_counts, digest, read_json
    from evaluators.tonguexpert_ensemble import bootstrap_scores, decision, fuse, group_weights, intervals, metrics_for

    locked = read_json(output / 'final_selection.json')
    require(locked['identity'] == identity and locked['selected'] in ('equal', 'shared')
            and locked['test_used_for_selection'] is False and locked['members'] == config['members']
            and locked['protocol_sha256'] == sha256(output / 'protocol.json')
            and locked['report_sha256'] == sha256(output / 'development_methods.json'), 'No valid locked ensemble')
    development = read_json(output / 'development_methods.json')
    require(decision(development['metrics'], config['selection']) == development['selection']
            and development['selection']['selected'] == locked['selected']
            and development['locked_weights'] == locked['weights'], 'Stored lock differs from development evidence')
    require(sha256(manifest_path) == manifest_sha, 'Fresh holdout manifest SHA256 differs')
    holdout = read_json(manifest_path)
    require(holdout.get('split') == 'fresh_holdout' and holdout.get('tasks') == source['tasks']
            and holdout.get('independence_audited') is True and bool(holdout.get('provenance'))
            and isinstance(holdout.get('rows'), list),
            'A fresh holdout with audited independence and matching tasks is required')
    tasks, rows = source['tasks'], holdout['rows']
    protocol = read_json(output / 'protocol.json')
    for key in ('sample_id', 'group_id', 'image_path', 'sha256', 'pixel_sha256'):
        require(not {row[key] for row in rows} & {row[key] for row in protocol['rows']}, f'Holdout overlaps development: {key}')
    require(rows and len({row['sample_id'] for row in rows}) == len(rows), 'Repeated or empty holdout sample IDs')
    require(len({row['image_path'] for row in rows}) == len(rows), 'Repeated holdout file paths')
    require(all(all(counts) for counts in class_counts(rows, tasks).values()), 'Holdout lacks a manual class')
    original_root = (ROOT / source['source']['dataset_dir']).resolve()
    original_sids = {path.stem for path in (original_root / source['source']['raw_dir']).glob('*.jpg')}
    for row in rows:
        path = (ROOT / row['image_path']).resolve()
        require(not path.is_relative_to(original_root) and path.stem not in original_sids
                and row['sample_id'].rsplit(':', 1)[-1] not in original_sids,
                'Historical TonguExpert images cannot be used as the new holdout')
        for task, spec in tasks.items():
            target = row[task]
            require(type(target) is int and (target == -100 or 0 <= target < len(spec['classes'])),
                    f'Invalid manual holdout label: {task}')
    plan = None
    if review_plan_path is not None:
        from scripts.peer_review_holdout import load_plan

        plan = load_plan(review_plan_path, review_plan_sha, manifest_sha,
                         sha256(output / 'final_selection.json'), holdout, sha256, require)
        require(not plan['secondary'] or locked['selected'] == 'equal',
                'The secondary equal-weight comparisons require the original equal-weight lock')
    for row in rows:
        require(image_hashes(ROOT / row['image_path']) == (row['sha256'], row['pixel_sha256']),
                f"Changed holdout image: {row['sample_id']}")
    session = output / 'sealed_test_session.json'
    evidence = {'status': 'started', 'started_at': datetime.now(timezone.utc).isoformat(),
                'holdout_manifest_sha256': manifest_sha, 'holdout_provenance': holdout['provenance'],
                'locked_selection_sha256': sha256(output / 'final_selection.json'), 'selection': locked['selected']}
    if plan is not None:
        evidence.update(peer_review_plan_sha256=review_plan_sha, peer_review_plan=plan)
    with session.open('x', encoding='utf-8') as file:
        json.dump(evidence, file, indent=2)
    probabilities, cache = member_predictions(config, rows, tasks, identity, output / 'sealed_test_cache', development=False)
    if plan is not None:
        from scripts.peer_review_holdout import score_locked_comparisons

        pools, results = score_locked_comparisons(probabilities, rows, tasks, config, locked, plan)
        evidence['peer_review_results'] = results
        pools['ensemble'] = pools.pop('locked_ensemble')
        metrics = results['scores']['locked_ensemble']
        archived_intervals = results['intervals']['locked_ensemble']
    else:
        fused = fuse(probabilities, locked['weights'])
        pools = {'ensemble': fused}
        metrics = metrics_for(fused, rows, tasks)
        group_draws = group_weights(rows, config['bootstrap_replicates'], config['seed'])
        scores = bootstrap_scores(fused, rows, tasks, group_draws)
        archived_intervals = intervals(scores)
    predictions = output / 'sealed_test_predictions.json'
    atomic_json(predictions, prediction_rows(rows, tasks, pools))
    atomic_json(session, {**evidence, 'status': 'complete', 'test_model_inference': True, 'scores': metrics,
                          'ci95': archived_intervals, 'member_cache': cache,
                          'predictions_sha256': sha256(predictions), 'row_count': len(rows),
                          'task_known_counts': dict(Counter(task for row in rows for task in tasks if row[task] >= 0)),
                          'cohort_sha256': digest(sorted(row['sample_id'] for row in rows))})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog='sealed-test manifest JSON: split=fresh_holdout, independence_audited=true, '
                                            'provenance, tasks from the source config, and rows containing sample_id, '
                                            'group_id, image_path, sha256, pixel_sha256 and integer targets per task.')
    parser.add_argument('stage', choices=('develop', 'sealed-test'))
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/tonguexpert_ensemble_v1.yaml')
    parser.add_argument('--holdout-manifest', type=Path)
    parser.add_argument('--holdout-sha256')
    parser.add_argument('--peer-review-plan', type=Path)
    parser.add_argument('--peer-review-plan-sha256')
    args = parser.parse_args()
    if bool(args.peer_review_plan) != bool(args.peer_review_plan_sha256):
        parser.error('The peer-review plan and its SHA256 are required together')
    if args.peer_review_plan and args.stage != 'sealed-test':
        parser.error('The peer-review plan only applies to sealed-test')
    if args.stage == 'sealed-test' and not (args.holdout_manifest and args.holdout_sha256):
        parser.error('sealed-test requires --holdout-manifest and --holdout-sha256')
    config, source, evidence, identity = load_protocol(args.config)
    output = ROOT / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    marker = output / '.active'
    with marker.open('x', encoding='utf-8') as handle:
        handle.write(f'{os.getpid()}\n')
    try:
        if args.stage == 'develop':
            require(not (output / 'sealed_test_session.json').exists(), 'Development is locked after test begins')
            develop(config, source, evidence, identity, output)
        else:
            sealed_test(config, source, identity, output, args.holdout_manifest, args.holdout_sha256.lower(),
                        review_plan_path=args.peer_review_plan,
                        review_plan_sha=args.peer_review_plan_sha256 and args.peer_review_plan_sha256.lower())
    finally:
        marker.unlink()


if __name__ == '__main__':
    main()
