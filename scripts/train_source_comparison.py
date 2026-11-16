"""One isolated A/B worker with resume and fixed-budget checkpoint evaluation."""
import argparse
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.source_comparison import load_comparison_config
from trainers.source_comparison import SourceComparisonTrainer
from trainers.transfer_trainer import atomic_json
from scripts.run_mixed_tongue_comparison import canonical_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--microbatch-size', type=int, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--initial-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config, baseline, policy, _ = load_comparison_config(args.config, ROOT, args.seed, args.microbatch_size)
    try:
        trainer = SourceComparisonTrainer(config, baseline, policy, ROOT, args.model, args.output_dir, args.initial_dir)
        snapshot = canonical_snapshot(config, baseline, policy)
        snapshot_path = args.output_dir / 'config_snapshot.json'
        if snapshot_path.exists() and json.loads(snapshot_path.read_text(encoding='utf-8')) != snapshot:
            raise ValueError('Output belongs to another paired protocol')
        atomic_json(snapshot_path, snapshot)
        report_path = args.output_dir / 'report.json'
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding='utf-8'))
            if report['fingerprint'] != trainer.fingerprint or report['epochs'] != config['training']['epochs']:
                raise ValueError('Existing paired run is incompatible')
            if report.get('snapshots'):
                return
        if args.resume and (args.output_dir / 'resume.pt').exists():
            trainer.load_resume(args.output_dir / 'resume.pt')
        trainer.fit()
    except torch.cuda.OutOfMemoryError as error:
        atomic_json(args.output_dir / 'oom.json', {'error': str(error), 'microbatch': args.microbatch_size})
        raise SystemExit(42)


if __name__ == '__main__':
    main()
