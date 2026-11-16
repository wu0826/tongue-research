"""Bounded, resumable TonguExpert RSI. No epoch-by-epoch stdout."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.tonguexpert import file_digest
from datasets.tonguexpert_rsi import (atomic_json, digest, load_config, prepare_data, read_json)
from evaluators.tonguexpert_rsi import apply_candidate, candidate, choose_search, combinations, compare

CONFIG = 'configs/tonguexpert_rsi_v1.yaml'
IMPLEMENTATION = [
    'datasets/tonguexpert_rsi.py', 'evaluators/tonguexpert_rsi.py', 'trainers/tonguexpert_rsi.py',
    'scripts/run_tonguexpert_rsi.py', 'scripts/verify_tonguexpert_rsi.py', 'scripts/analyze_tonguexpert_errors.py',
    'datasets/tonguexpert.py', 'datasets/transforms.py', 'datasets/image_preprocessing.py',
    'datasets/instance_augmentation.py', 'models/tongue_transfer.py', 'models/independent_tongue.py',
    'models/classification/__init__.py', 'models/classification/vit.py',
    'models/classification/torchvision_backbones.py', 'trainers/precision.py',
    'trainers/transfer_trainer.py', 'trainers/source_comparison.py',
    'evaluators/probability_metrics.py', 'evaluators/classification_metrics.py', 'RSI_EXPERIMENT.md']


def now():
    return datetime.now(timezone.utc).isoformat()


def freeze_record(path, record, timestamps=()):
    """Never rewrite a pre-training decision/review timestamp on resume."""
    path = Path(path)
    if path.exists():
        previous = read_json(path)
        strip = lambda value: {k: v for k, v in value.items() if k not in timestamps}
        if strip(previous) != strip(record):
            raise ValueError('An immutable scientific record changed: ' + str(path))
        return previous
    atomic_json(path, record)
    return record


def freeze(config, baseline, verify_images=False):
    import platform
    import numpy
    import torch
    import torchvision
    rows, folds, data = prepare_data(config, baseline, ROOT, verify_images)
    snapshot = {'config': config, 'baseline': baseline, 'data': data,
                'implementation': {name: file_digest(ROOT / name) for name in IMPLEMENTATION},
                'imagenet': {name: file_digest(ROOT / path) for name, path in baseline['models'].items()},
                'environment': {'python': platform.python_version(), 'torch': str(torch.__version__),
                                'torchvision': str(torchvision.__version__), 'numpy': numpy.__version__,
                                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
                'academic_integrity': {'primary': 'mean_of_four_task_accuracy_on_known_labels',
                    'target_test_ACC': .9, 'test_selection_forbidden': True, 'fixed_test_seed': 42,
                    'unknown_is_negative': False, 'legacy_feature_weights_reused': False,
                    'maximum_candidates': 8, 'maximum_full_training_trajectories': 51}}
    path = ROOT / config['output_dir'] / 'protocol.json'
    if path.exists():
        protocol = read_json(path)
        if protocol['snapshot'] != snapshot or protocol['protocol_sha'] != digest(protocol['snapshot']):
            raise ValueError('Frozen RSI protocol changed; do not modify an experiment in flight')
    else:
        protocol = {'created_at': now(), 'snapshot': snapshot, 'protocol_sha': digest(snapshot)}
        atomic_json(path, protocol)
    return protocol, rows, folds


def case_rows(rows, folds, role, fold):
    if role == 'inner':
        return ([r for r in folds if r['fold'] != fold], [r for r in folds if r['fold'] == fold], f'inner_fold{fold}')
    if role == 'confirmation':
        return ([r for r in rows if r['split'] == 'train'], [r for r in rows if r['split'] == 'val'], 'confirmation')
    raise ValueError('Test cannot enter a training worker')


def worker(args, config, baseline):
    import torch
    from trainers.tonguexpert_rsi import RSITrainer
    protocol, rows, folds = freeze(config, baseline)
    proposal = read_json(args.proposal)
    reviewed = candidate(proposal['id'], proposal['overrides'], proposal['parents'])
    if proposal != reviewed:
        raise ValueError('Candidate lacks the fixed literature review / whitelist')
    effective = apply_candidate(config, proposal)
    effective['candidate_id'] = proposal['id']
    if args.batch_size:
        effective['training']['batch_size'] = args.batch_size
    train, val, case = case_rows(rows, folds, args.role, args.fold)
    trainer = RSITrainer(effective, baseline, ROOT, train, val, args.model, args.seed, args.case_dir,
                         protocol['protocol_sha'], case)
    resume = Path(args.case_dir) / 'resume.pt'
    if resume.exists():
        trainer.resume(resume)
    try:
        trainer.fit()
    except torch.cuda.OutOfMemoryError:
        atomic_json(Path(args.case_dir) / 'failure.json', {'reason': 'CUDA_OOM', 'at': now(), 'batch_size': args.batch_size})
        return 42
    return 0


def child(command, logfile):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with logfile.open('a', encoding='utf-8') as handle:
        result = subprocess.run([sys.executable, '-B', *command], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return result.returncode


def run_case(config_path, config, proposal, role, model, seed, fold=0, batch=8):
    output = ROOT / config['output_dir']
    directory = output / 'runs' / f'{role}_batch{batch}' / model / proposal['id'] / f'seed{seed}_fold{fold}'
    directory.mkdir(parents=True, exist_ok=True)
    proposal_path = directory / 'candidate_review.json'
    if proposal_path.exists() and read_json(proposal_path)['proposal'] != proposal:
        raise ValueError('Cannot replace a previous candidate')
    freeze_record(proposal_path, {'reviewed_at': now(), 'proposal': proposal,
                'review_document_sha': file_digest(ROOT / 'RSI_EXPERIMENT.md'), 'test_metrics_used': False}, ('reviewed_at',))
    proposal_file = directory / 'proposal.json'
    freeze_record(proposal_file, proposal)
    if shutil.disk_usage(ROOT).free < 8 * 2**30:
        raise RuntimeError('Fewer than 8 GiB free; stop before writing another checkpoint')
    report_path, verification_path = directory / 'report.json', directory / 'verification.json'
    if not report_path.exists():
        if len(list((output / 'runs').rglob('report.json'))) >= 51:
            raise RuntimeError('Prespecified 51 completed-trajectory budget exhausted, including OOM replay')
        atomic_json(output / 'status.json', {'status': 'running', 'role': role, 'model': model,
                    'candidate': proposal['id'], 'seed': seed, 'fold': fold, 'active_case': str(directory),
                    'test_evaluated': False, 'monitoring': 'stat_only_do_not_open_live_progress_json'})
        rc = child(['scripts/run_tonguexpert_rsi.py', '--config', config_path, '--worker',
                    '--proposal', str(proposal_file), '--role', role, '--model', model, '--seed', str(seed),
                    '--fold', str(fold), '--case-dir', str(directory), '--batch-size', str(batch)], directory / 'worker.log')
        if rc:
            atomic_json(directory / 'worker_exit.json', {'exit_code': rc, 'at': now()})
            if rc == 42:
                raise MemoryError('OOM: paired stage must restart at a smaller physical batch')
            raise RuntimeError('Training worker failed: ' + str(directory))
    if not verification_path.exists():
        rc = child(['scripts/verify_tonguexpert_rsi.py', '--config', config_path, '--case-dir', str(directory)],
                   directory / 'verify.log')
        if rc:
            raise RuntimeError('Independent verification failed: ' + str(directory))
    report, verified = read_json(report_path), read_json(verification_path)
    if (verified['status'] != 'passed' or verified['report_sha'] != file_digest(report_path)
            or verified['checkpoint_sha'] != file_digest(directory / 'epoch100.pt')):
        raise ValueError('Verification does not cover the current report')
    return {**report, 'directory': directory.relative_to(ROOT).as_posix(), 'verification': verified['status']}


def inner_stage(config_path, config, batch):
    output = ROOT / config['output_dir']
    baseline_proposal = candidate('baseline', {})
    baseline = [run_case(config_path, config, baseline_proposal, 'inner', config['search_model'], config['seed'], fold, batch)
                for fold in range(config['folds'])]
    results = []
    for name, overrides in config['candidates'].items():
        proposal = candidate(name, overrides)
        values = [run_case(config_path, config, proposal, 'inner', config['search_model'], config['seed'], fold, batch)
                  for fold in range(config['folds'])]
        results.append({'proposal': proposal, 'decision': compare(values, baseline, config['selection']),
                        'cases': [v['directory'] for v in values]})
        atomic_json(output / f'inner_batch{batch}.json', {'status': 'round1_running', 'results': results, 'test_evaluated': False})
    proposals = combinations(results, config['selection'])
    freeze_record(output / f'round2_batch{batch}.json', {'created_at': now(), 'based_only_on_inner_folds': True,
                'policy': 'top2_then_top3_positive_gain_and_safeguards', 'proposals': proposals,
                'literature_review': 'RSI_EXPERIMENT.md, interaction is an empirical hypothesis'}, ('created_at',))
    for proposal in proposals:
        values = [run_case(config_path, config, proposal, 'inner', config['search_model'], config['seed'], fold, batch)
                  for fold in range(config['folds'])]
        results.append({'proposal': proposal, 'decision': compare(values, baseline, config['selection']),
                        'cases': [v['directory'] for v in values]})
    if len(results) > config['selection']['max_candidates']:
        raise ValueError('Candidate search budget exceeded')
    selected = choose_search(results)
    freeze_record(output / 'search_selection.json', {'selected_at': now(), 'batch_size': batch,
                'proposal': selected, 'results': results, 'test_evaluated': False,
                'selection_scope': 'ConvNeXt train-only inner folds; no outer-val selection of candidate'}, ('selected_at',))
    return selected


def confirmation_stage(config_path, config, proposal, batch):
    import statistics
    output = ROOT / config['output_dir']
    rows = []
    for model in config['models']:
        base = [run_case(config_path, config, candidate('baseline', {}), 'confirmation', model, seed, batch=batch)
                for seed in config['confirmation_seeds']]
        changed = ([run_case(config_path, config, proposal, 'confirmation', model, seed, batch=batch)
                    for seed in config['confirmation_seeds']] if proposal['id'] != 'baseline' else base)
        decision = compare(changed, base, config['selection'], confirmation=True)
        use_candidate = proposal['id'] != 'baseline' and decision['accepted']
        selected_cases = changed if use_candidate else base
        selected_proposal = proposal if use_candidate else candidate('baseline', {})
        rows.append({'model': model, 'selected_proposal': selected_proposal,
                     'decision': decision, 'baseline_cases': [r['directory'] for r in base],
                     'candidate_cases': [r['directory'] for r in changed],
                     'selected_cases': [r['directory'] for r in selected_cases],
                     'mean_ACC': statistics.mean(r['metrics']['ACC'] for r in selected_cases),
                     'mean_F1': statistics.mean(r['metrics']['F1-score'] for r in selected_cases)})
        atomic_json(output / f'confirmation_batch{batch}.json', {'models': rows, 'test_evaluated': False})
    winner = sorted(rows, key=lambda r: (-r['mean_ACC'], -r['mean_F1'], r['model']))[0]
    selected_directory = next(path for path in winner['selected_cases'] if Path(path).name.startswith('seed42_'))
    baseline_directory = next(path for path in winner['baseline_cases'] if Path(path).name.startswith('seed42_'))
    selection = {'locked_at': now(), 'model': winner['model'], 'seed': config['test']['seed'],
                 'epoch': config['selection']['epoch'], 'proposal': winner['selected_proposal'],
                 'model_selection': 'outer-development-val_three-seed_mean_ACC_then_F1_then_model_name',
                 'candidate_selection': 'inner_folds_only', 'confirmation': rows,
                 'test_used_for_selection': False, 'checkpoints': {}}
    for label, directory in [('selected_pipeline', selected_directory), ('same_model_baseline', baseline_directory)]:
        path = ROOT / directory / 'epoch100.pt'
        selection['checkpoints'][label] = {'directory': directory, 'checkpoint_sha': file_digest(path),
                                          'report_sha': file_digest(ROOT / directory / 'report.json')}
    target = output / 'final_selection.json'
    if target.exists():
        old = read_json(target)
        if {k: v for k, v in old.items() if k != 'locked_at'} != {k: v for k, v in selection.items() if k != 'locked_at'}:
            raise ValueError('Final selection has already been locked')
    else:
        atomic_json(target, selection)
    return selection


def run_pipeline(config_path, config, baseline):
    output = ROOT / config['output_dir']
    protocol, _, _ = freeze(config, baseline, verify_images=True)
    if (output / 'final_test.json').exists():
        if child(['scripts/report_tonguexpert_rsi.py', '--config', config_path], output / 'report.log'):
            raise RuntimeError('Completed test exists, report regeneration failed')
        atomic_json(output / 'status.json', {'status': 'completed', 'protocol_sha': protocol['protocol_sha'],
                    'test_evaluated': True, 'target_reached': read_json(output / 'final_test.json')['target_reached']})
        return read_json(output / 'final_test.json')
    if child(['scripts/analyze_tonguexpert_errors.py', '--config', config_path], output / 'diagnostics.log'):
        raise RuntimeError('Historical development-error audit failed before candidate experiments')
    selected = None
    for batch in (8, 4, 2, 1):
        try:
            selected = inner_stage(config_path, config, batch)
            break
        except MemoryError as error:
            atomic_json(output / f'oom_inner_batch{batch}.json', {'reason': str(error), 'at': now(),
                        'policy': 'rerun entire matched stage with smaller batch; retain failed attempts'})
    if selected is None:
        raise RuntimeError('No feasible matched inner batch')
    confirmed = False
    for batch in (8, 4, 2, 1):
        try:
            confirmation_stage(config_path, config, selected, batch)
            confirmed = True
            break
        except MemoryError as error:
            atomic_json(output / f'oom_confirmation_batch{batch}.json', {'reason': str(error), 'at': now()})
    if not confirmed:
        raise RuntimeError('No feasible matched confirmation batch')
    # Re-audit development image contents, data and code before unsealing test.
    freeze(config, baseline, verify_images=True)
    if child(['scripts/verify_tonguexpert_rsi.py', '--config', config_path, '--final-test'], output / 'final_test.log'):
        raise RuntimeError('Frozen final-test session failed; do not change models based on partial results')
    if child(['scripts/report_tonguexpert_rsi.py', '--config', config_path], output / 'report.log'):
        raise RuntimeError('RSI report generation failed')
    atomic_json(output / 'status.json', {'status': 'completed', 'protocol_sha': protocol['protocol_sha'],
                'test_evaluated': True, 'target_reached': read_json(output / 'final_test.json')['target_reached']})
    return read_json(output / 'final_test.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=CONFIG)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--proposal')
    parser.add_argument('--role', choices=['inner', 'confirmation'])
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--case-dir')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    config, baseline = load_config(ROOT / args.config, ROOT)
    if args.worker:
        return worker(args, config, baseline)
    if args.prepare_only:
        protocol, _, _ = freeze(config, baseline, verify_images=True)
        print(json.dumps({'status': 'prepared', 'protocol_sha': protocol['protocol_sha'], 'test_evaluated': False}))
        return 0
    try:
        result = run_pipeline(args.config, config, baseline)
        print(json.dumps({'status': 'completed', 'target_reached': result['target_reached']}))
    except Exception as error:
        atomic_json(ROOT / config['output_dir'] / 'failure.json', {'at': now(), 'error': repr(error),
                    'action': 'stop; retain evidence; do not silently change the protocol'})
        raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
