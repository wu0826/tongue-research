"""Run predeclared source pairs; runtime OOM restarts both groups at the same microbatch."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.source_comparison import load_comparison_config, prepare_comparison_data
from trainers.mixed_tongue import build_mixed_model, positive_set_loss, require_training_enabled
from trainers.precision import PrecisionPolicy
from trainers.transfer_trainer import masked_task_loss, seed_all, atomic_json

PROFILES = {'A': ROOT / 'configs/comparison_te_only_v1.yaml', 'B': ROOT / 'configs/comparison_te_shezhen_v1.yaml'}


def preflight_attempt(config, baseline, policy, model_name, micro, device):
    seed_all(config['seed'])
    model = build_mixed_model(config, baseline, policy, model_name, ROOT).to(device)
    model.train()
    model.set_warmup(False)
    precision = PrecisionPolicy(config['training']['precision'], device)
    optimizer = torch.optim.AdamW(model.parameter_groups(config['training']['backbone_lr'], config['training']['head_lr']))
    image = torch.rand(micro, 3, 224, 224, device=device)
    targets = torch.zeros(micro, len(baseline['tasks']), dtype=torch.long, device=device)
    weights = {key: torch.ones(len(spec['classes']), device=device) for key, spec in baseline['tasks'].items()}
    with precision.autocast():
        outputs = model(image)
        loss = masked_task_loss(outputs['phenotype'], targets, list(baseline['tasks']), weights)
        target = {'labels': torch.arange(21) % len(policy['native_classes']),
                  'boxes': torch.tensor([[.1, .2, .8, .9]]).repeat(21, 1)}
        loss = loss + positive_set_loss(outputs['native_logits'][0], outputs['native_boxes'][0], target, config['adapter'])[0]
    precision.step(loss, optimizer, model.parameters(), config['training']['grad_clip_norm'])
    return precision.mode


def preflight(config, baseline, policy, model_name, output):
    path = output / 'preflight.json'
    if path.exists():
        saved = json.loads(path.read_text(encoding='utf-8'))
        return int(saved['microbatch_size'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    micro = config['training']['physical_microbatch_size']
    while micro >= config['training']['min_microbatch_size']:
        failed = False
        try:
            mode = preflight_attempt(config, baseline, policy, model_name, micro, device)
        except torch.cuda.OutOfMemoryError:
            failed = True
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if not failed:
            atomic_json(path, {'status': 'passed', 'model': model_name, 'microbatch_size': micro,
                               'precision': mode, 'data': 'synthetic_only', 'real_data_optimizer_steps': 0})
            return micro
        if micro == 1:
            raise RuntimeError('Synthetic memory preflight failed even at microbatch 1')
        micro = max(1, micro // 2)
    raise RuntimeError('No valid preflight microbatch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+')
    args = parser.parse_args()
    config, baseline, policy, plan = load_comparison_config(PROFILES['B'], ROOT)
    require_training_enabled(config, policy)
    prepare_comparison_data(config, baseline, plan, ROOT)
    models = args.models or plan['models']
    if not models or any(model not in plan['models'] for model in models):
        raise ValueError('Model is not predeclared in comparison')
    output = ROOT / plan['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    protocol_snapshot = {'plan': plan, 'baseline': baseline, 'policy': policy,
                         'implementation_sha256': config['comparison']['implementation_sha256']}
    protocol_snapshot = json.loads(json.dumps(protocol_snapshot))
    protocol_path = output / 'protocol_snapshot.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding='utf-8')) != protocol_snapshot:
        raise ValueError('Output belongs to another source-comparison protocol')
    atomic_json(protocol_path, protocol_snapshot)
    status = {'status': 'running', 'models': models, 'seeds': plan['seeds'], 'completed_pairs': [], 'test_evaluated': False}
    atomic_json(output / 'run_status.json', status)
    try:
        for model in models:
            for seed in plan['seeds']:
                pair_dir = output / model / f'seed{seed}'
                pair_dir.mkdir(parents=True, exist_ok=True)
                result_path, state_path = pair_dir / 'pair_result.json', pair_dir / 'pair_state.json'
                if result_path.exists():
                    status['completed_pairs'].append(model + '/' + str(seed))
                    atomic_json(output / 'run_status.json', status)
                    continue
                if state_path.exists():
                    state = json.loads(state_path.read_text(encoding='utf-8'))
                else:
                    micro = preflight(config, baseline, policy, model, pair_dir)
                    state = {'attempt': 1, 'microbatch': micro, 'attempts': []}
                while True:
                    attempt_dir = pair_dir / f"attempt{state['attempt']:02d}_micro{state['microbatch']}"
                    restart_pair = False
                    for group in ('A', 'B'):
                        group_dir = attempt_dir / group
                        group_dir.mkdir(parents=True, exist_ok=True)
                        status.update(active_model=model, active_group=group, active_seed=seed)
                        atomic_json(output / 'run_status.json', status)
                        command = [sys.executable, '-B', str(ROOT / 'scripts/train_source_comparison.py'),
                                   '--config', str(PROFILES[group]), '--model', model, '--seed', str(seed),
                                   '--microbatch-size', str(state['microbatch']), '--output-dir', str(group_dir),
                                   '--initial-dir', str(pair_dir / 'initialization'), '--resume']
                        with (group_dir / 'worker.log').open('a', encoding='utf-8') as handle:
                            process = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                                     env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
                        state['attempts'].append({'attempt': state['attempt'], 'group': group,
                                                  'microbatch': state['microbatch'], 'exit_code': process.returncode})
                        atomic_json(state_path, state)
                        if process.returncode == 42 and state['microbatch'] > 1:
                            state.update(attempt=state['attempt'] + 1, microbatch=max(1, state['microbatch'] // 2))
                            atomic_json(state_path, state)
                            restart_pair = True
                            break
                        if process.returncode != 0:
                            raise RuntimeError(f'Source comparison worker failed; inspect {group_dir / "worker.log"}')
                    if not restart_pair:
                        break
                reports = {group: json.loads((attempt_dir / group / 'report.json').read_text(encoding='utf-8')) for group in ('A', 'B')}
                if reports['A']['common_initial_model_sha256'] != reports['B']['common_initial_model_sha256']:
                    raise AssertionError('Paired groups did not start with the same model')
                if reports['A']['training_implementation_sha256'] != reports['B']['training_implementation_sha256']:
                    raise AssertionError('Paired groups used different training implementations')
                atomic_json(result_path, {'status': 'completed', 'model': model, 'seed': seed, 'microbatch': state['microbatch'],
                                         'groups': {group: str((attempt_dir / group).relative_to(ROOT)) for group in ('A', 'B')},
                                         'test_evaluated': False})
                status['completed_pairs'].append(model + '/' + str(seed))
                atomic_json(output / 'run_status.json', status)
        atomic_json(output / 'run_status.json', {**status, 'status': 'completed'})
    except Exception as error:
        atomic_json(output / 'run_status.json', {**status, 'status': 'failed', 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
