"""Guarded mixed-source worker; CUDA OOM exit code supports the existing batch retry runner."""
import argparse
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.mixed_tongue import load_mixed_config
from trainers.mixed_tongue import MixedTrainer, require_training_enabled
from trainers.transfer_trainer import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/mixed_tongue_3000.yaml')
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--device')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config, baseline, policy = load_mixed_config(args.config, ROOT)
    require_training_enabled(config, policy)
    try:
        trainer = MixedTrainer(config, baseline, policy, ROOT, args.model, args.output_dir, args.batch_size, args.device)
        report_path = args.output_dir / 'report.json'
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding='utf-8'))
            if report['fingerprint'] != trainer.fingerprint or report['status'] != 'completed':
                raise ValueError('Existing report is incompatible')
            return
        if args.resume and (args.output_dir / 'resume.pt').exists():
            trainer.load_resume(args.output_dir / 'resume.pt')
        trainer.fit()
    except torch.cuda.OutOfMemoryError as error:
        atomic_json(args.output_dir / 'oom.json', {'model': args.model, 'error': str(error),
                                                  'batch_size': args.batch_size or config['training']['batch_size']})
        raise SystemExit(42)


if __name__ == '__main__':
    main()
