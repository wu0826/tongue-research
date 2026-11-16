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
from trainers import ClassificationTrainer


def _to_optional_int(value: int | None) -> int | None:
    return None if value is None else int(value)


def _apply_runtime_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    runtime_config = config.setdefault("runtime", {})
    classification_config = config.setdefault("classification", {})
    optimizer_config = classification_config.setdefault("optimizer", {})
    if args.batch_size is not None:
        runtime_config["batch_size"] = args.batch_size
    if args.num_workers is not None:
        runtime_config["num_workers"] = args.num_workers
    if args.epochs is not None:
        runtime_config["epochs"] = args.epochs
    if args.val_split_ratio is not None:
        runtime_config["val_split_ratio"] = args.val_split_ratio
    if args.max_train_batches is not None:
        runtime_config["max_train_batches"] = _to_optional_int(args.max_train_batches)
    if args.max_val_batches is not None:
        runtime_config["max_val_batches"] = _to_optional_int(args.max_val_batches)
    if args.device is not None:
        runtime_config["device"] = args.device
    if args.lr is not None:
        optimizer_config["lr"] = args.lr
    if args.weight_decay is not None:
        optimizer_config["weight_decay"] = args.weight_decay

    if args.save_json is not None and args.train:
        classification_config["output_dir"] = str(args.save_json.parent)


def _apply_smoke_test_overrides(config: dict[str, Any], args: argparse.Namespace) -> None:
    runtime_config = config.setdefault("runtime", {})
    classification_config = config.setdefault("classification", {})
    optimizer_config = classification_config.setdefault("optimizer", {})
    runtime_config["epochs"] = args.epochs if args.epochs is not None else 1
    runtime_config["batch_size"] = args.batch_size if args.batch_size is not None else 4
    runtime_config["num_workers"] = args.num_workers if args.num_workers is not None else 0
    if args.val_split_ratio is not None:
        runtime_config["val_split_ratio"] = args.val_split_ratio
    runtime_config["max_train_batches"] = (
        args.max_train_batches if args.max_train_batches is not None else 1
    )
    runtime_config["max_val_batches"] = (
        args.max_val_batches if args.max_val_batches is not None else 1
    )
    runtime_config["dry_run_only"] = False

    feature_pipeline_config = config.setdefault("feature_pipeline", {})
    feature_pipeline_config["mode"] = "original"
    feature_pipeline_config["use_mask_guided_module"] = False
    feature_pipeline_config["use_mask_adapter"] = False
    if args.lr is not None:
        optimizer_config["lr"] = args.lr
    if args.weight_decay is not None:
        optimizer_config["weight_decay"] = args.weight_decay

    if args.save_json is not None:
        classification_config["output_dir"] = str(args.save_json.with_suffix(""))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or smoke-test the classification baseline.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--val-split-ratio", type=float, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save-json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_project_config(args.config.resolve())

    if args.smoke_test:
        _apply_smoke_test_overrides(config, args)
    else:
        _apply_runtime_overrides(config, args)

    trainer = ClassificationTrainer(config, project_root=ROOT)
    runtime_config = config.get("runtime", {})
    should_train = args.train or args.smoke_test or not bool(runtime_config.get("dry_run_only", True))

    if args.dry_run:
        should_train = False

    report = trainer.fit() if should_train else trainer.dry_run_summary(batch_size=args.batch_size)
    if args.smoke_test:
        report["smoke_test"] = True

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
