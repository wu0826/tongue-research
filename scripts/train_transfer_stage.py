"""Train one phenotype/constitution stage in an isolated GPU process."""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.tongue_dataset import load_project_config
from trainers.transfer_trainer import TransferTrainer, atomic_json

OOM_EXIT_CODE = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/transfer_comparison.yaml')
    parser.add_argument('--model', required=True)
    parser.add_argument('--stage', choices=['phenotype', 'constitution'], required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--source-checkpoint', type=Path)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--device')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    config = load_project_config(args.config)
    if config.get('scope') == 'phenotype' and args.stage != 'phenotype':
        raise ValueError('Feature-only configuration cannot train constitution')
    if config.get('training_enabled') is False:
        raise ValueError('Training is disabled pending holdout/transfer-plan review')
    try:
        trainer = TransferTrainer(config, ROOT, args.model, args.stage, args.output_dir,
                                  args.source_checkpoint, args.batch_size, args.device, args.smoke_test)
        report_path = args.output_dir / 'report.json'
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding='utf-8'))
            if report['fingerprint'] != trainer.fingerprint or report['status'] != 'completed':
                raise ValueError('Existing report does not match the requested completed experiment')
            print(json.dumps({'status': 'already_completed', 'model': args.model, 'stage': args.stage}), flush=True)
            return
        resume_path = args.output_dir / 'resume.pt'
        if args.resume and resume_path.exists():
            trainer.load_resume(resume_path)
        trainer.fit()
    except torch.cuda.OutOfMemoryError as error:
        atomic_json(args.output_dir / 'oom.json', {'model': args.model, 'stage': args.stage,
                                                  'batch_size': args.batch_size or config['training']['batch_size'],
                                                  'precision': config['training']['precision'], 'error': str(error)})
        raise SystemExit(OOM_EXIT_CODE)


if __name__ == '__main__':
    main()
