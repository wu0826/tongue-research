"""Continue verified batch8 trials to 100; OOM replays both sources at a smaller batch."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trainers.independent_formal import load_formal_config, IndependentFormalTrainer
from trainers.transfer_trainer import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/independent_formal336_v1.yaml')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--model')
    parser.add_argument('--source')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    config, mixed, baseline, policy, trial, audit = load_formal_config(args.config, ROOT, args.batch_size if args.worker else None)
    output = ROOT / config['output_dir']
    if args.worker:
        import torch
        if args.model not in config['models'] or args.source not in config['sources'] or args.output_dir is None:
            raise ValueError('Unregistered independent formal worker')
        try:
            trainer = IndependentFormalTrainer(config, mixed, baseline, policy, ROOT, args.model, args.source, args.output_dir)
            report_path = args.output_dir / 'report.json'
            if report_path.exists():
                report = json.loads(report_path.read_text(encoding='utf-8'))
                if report['fingerprint'] == trainer.fingerprint and report['epochs'] == 100 and report.get('snapshots'):
                    return
                if report['fingerprint'] != trainer.fingerprint:
                    raise ValueError('Completed output belongs to another formal protocol')
            if (args.output_dir / 'resume.pt').exists():
                trainer.load_resume(args.output_dir / 'resume.pt')
            elif args.batch_size == 8:
                trainer.promote_trial(trial, audit)
            trainer.fit()
        except torch.cuda.OutOfMemoryError as error:
            atomic_json(args.output_dir / 'oom.json', {'error': str(error), 'physical_batch_size': args.batch_size})
            raise SystemExit(42)
        return
    protocol_path = output / 'protocol_snapshot.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding='utf-8')) != config:
        raise ValueError('Formal output belongs to another protocol')
    atomic_json(protocol_path, config)
    status = {'status': 'running', 'completed_models': [], 'test_evaluated': False}
    atomic_json(output / 'run_status.json', status)
    try:
        for model in config['models']:
            model_dir = output / model
            state_path, result_path = model_dir / 'pair_state.json', model_dir / 'pair_result.json'
            if result_path.exists():
                status['completed_models'].append(model)
                atomic_json(output / 'run_status.json', status)
                continue
            state = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {'attempt': 1, 'batch_size': 8, 'attempts': []}
            while True:
                directory = model_dir / f"attempt{state['attempt']:02d}_batch{state['batch_size']}"
                restart = False
                for source in config['sources']:
                    source_dir = directory / source
                    source_dir.mkdir(parents=True, exist_ok=True)
                    status.update(active_model=model, active_source=source, physical_batch_size=state['batch_size'])
                    atomic_json(output / 'run_status.json', status)
                    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--config', str(args.config), '--worker',
                               '--model', model, '--source', source, '--batch-size', str(state['batch_size']), '--output-dir', str(source_dir)]
                    with (source_dir / 'worker.log').open('a', encoding='utf-8') as handle:
                        process = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                                 env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
                    state['attempts'].append({'attempt': state['attempt'], 'source': source, 'batch_size': state['batch_size'], 'exit_code': process.returncode})
                    atomic_json(state_path, state)
                    if process.returncode == 42 and state['batch_size'] > 1:
                        state.update(attempt=state['attempt'] + 1, batch_size=state['batch_size'] // 2)
                        atomic_json(state_path, state)
                        restart = True
                        break
                    if process.returncode:
                        raise RuntimeError(f'Formal source worker failed ({process.returncode}); inspect {source_dir / "worker.log"}')
                if not restart:
                    break
            reports = [json.loads((directory / source / 'report.json').read_text(encoding='utf-8')) for source in config['sources']]
            if len({row['source_initial_model_sha256'] for row in reports}) != 1:
                raise ValueError('Formal source initial model states differ')
            atomic_json(result_path, {'status': 'completed', 'batch_size': state['batch_size'], 'test_evaluated': False,
                'groups': {source: str((directory / source).relative_to(ROOT)) for source in config['sources']}})
            status['completed_models'].append(model)
            atomic_json(output / 'run_status.json', status)
        atomic_json(output / 'run_status.json', {**status, 'status': 'completed'})
    except Exception as error:
        atomic_json(output / 'run_status.json', {**status, 'status': 'failed', 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
