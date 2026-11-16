from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.tongue_dataset import load_project_config
from scripts.predict_masks import predict_single_image, resolve_checkpoint_path, resolve_output_dir
from trainers import ClassificationTrainer, SegmentationTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end inference skeleton entrypoint.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--input-image", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_project_config(config_path)
    project_root = ROOT

    if args.input_image is not None and config.get("inference", {}).get("use_segmentation", True):
        checkpoint_path = resolve_checkpoint_path(config, project_root, args.checkpoint)
        output_dir = resolve_output_dir(config, project_root, args.output_dir)
        segmentation_report = predict_single_image(
            config=config,
            project_root=project_root,
            checkpoint_path=checkpoint_path,
            image_path=args.input_image,
            output_dir=output_dir,
        )
        status = "segmentation_visualization_ready"
    else:
        segmentation_report = SegmentationTrainer(config).dry_run_summary(batch_size=1)
        status = "skeleton"

    classification_report = ClassificationTrainer(config).dry_run_summary(batch_size=1)
    report = {
        "status": status,
        "use_segmentation": config.get("inference", {}).get("use_segmentation", True),
        "include_retrieval": config.get("inference", {}).get("include_retrieval", False),
        "include_risk_notice": config.get("inference", {}).get("include_risk_notice", True),
        "input_image": str(args.input_image.resolve()) if args.input_image is not None else None,
        "segmentation": segmentation_report,
        "classification": classification_report,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
