from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.tongue_dataset import load_project_config
from trainers import SegmentationTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the TransUNet semantic segmentation baseline.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--val-split-ratio", type=float, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--save-json", type=Path, default=None)
    return parser.parse_args()


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    runtime_config = config.setdefault("runtime", {})
    segmentation_config = config.setdefault("segmentation", {})
    optimizer_config = segmentation_config.setdefault("optimizer", {})

    if args.output_dir is not None:
        segmentation_config["output_dir"] = str(args.output_dir)
    if args.epochs is not None:
        runtime_config["epochs"] = args.epochs
    if args.batch_size is not None:
        runtime_config["batch_size"] = args.batch_size
    if args.num_workers is not None:
        runtime_config["num_workers"] = args.num_workers
    if args.device is not None:
        runtime_config["device"] = args.device
    if args.val_split_ratio is not None:
        runtime_config["val_split_ratio"] = args.val_split_ratio
    if args.max_train_batches is not None:
        runtime_config["max_train_batches"] = args.max_train_batches
    if args.max_val_batches is not None:
        runtime_config["max_val_batches"] = args.max_val_batches
    if args.lr is not None:
        optimizer_config["lr"] = args.lr
    if args.weight_decay is not None:
        optimizer_config["weight_decay"] = args.weight_decay

    return config


def main() -> int:
    args = parse_args()
    config = load_project_config(args.config.resolve())
    config = apply_overrides(config, args)
    trainer = SegmentationTrainer(
        config,
        output_dir=config.get("segmentation", {}).get("output_dir"),
        project_root=ROOT,
    )
    report = trainer.fit()

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
