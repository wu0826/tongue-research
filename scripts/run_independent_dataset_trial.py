"""Run only the authorized three-epoch, batch8 source-independent real-data trials."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.independent_tongue import load_independent_config, prepare_independent_data
from trainers.transfer_trainer import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/independent_trial336_v1.yaml')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--model')
    parser.add_argument('--source')
    args = parser.parse_args()
    config, mixed, baseline, policy = load_independent_config(args.config, ROOT)
    output = ROOT / config['output_dir']
    if args.worker:
        import torch
        from trainers.independent_tongue import IndependentTrainer
        if args.model not in config['models'] or args.source not in config['sources']:
            raise ValueError('Unregistered independent trial model or source')
        directory = output / args.model / args.source
        try:
            trainer = IndependentTrainer(config, mixed, baseline, policy, ROOT, args.model, args.source, directory)
            if (directory / 'report.json').exists():
                report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
                if report['fingerprint'] != trainer.fingerprint or report['epochs'] != config['training']['epochs']:
                    raise ValueError('Existing trial report is incompatible')
                return
            if (directory / 'resume.pt').exists():
                trainer.load_resume(directory / 'resume.pt')
            trainer.fit()
        except torch.cuda.OutOfMemoryError as error:
            atomic_json(directory / 'oom.json', {'error': str(error), 'requested_batch_size': 8})
            raise SystemExit(42)
        return
    prepare_independent_data(config, mixed, baseline, ROOT)
    status = {'status': 'running', 'completed_runs': [], 'test_evaluated': False, 'trial_epochs': config['training']['epochs']}
    atomic_json(output / 'run_status.json', status)
    try:
        for model in config['models']:
            initial = None
            for source in config['sources']:
                directory = output / model / source
                directory.mkdir(parents=True, exist_ok=True)
                status.update(active_model=model, active_source=source)
                atomic_json(output / 'run_status.json', status)
                command = [sys.executable, '-B', str(Path(__file__).resolve()), '--config', str(args.config),
                           '--worker', '--model', model, '--source', source]
                with (directory / 'worker.log').open('a', encoding='utf-8') as handle:
                    result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
                if result.returncode:
                    raise RuntimeError(f'Independent batch8 worker failed ({result.returncode}); inspect {directory / "worker.log"}')
                report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
                if initial is not None and report['source_initial_model_sha256'] != initial:
                    raise ValueError('Source trials did not use identical initial model states')
                initial = report['source_initial_model_sha256']
                status['completed_runs'].append(model + '/' + source)
                atomic_json(output / 'run_status.json', status)
        atomic_json(output / 'run_status.json', {**status, 'status': 'completed'})
    except Exception as error:
        atomic_json(output / 'run_status.json', {**status, 'status': 'failed', 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
