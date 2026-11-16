from __future__ import annotations

import argparse
import copy
import json
import sys
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from torch import nn

from datasets.base_dataset import DatasetRecord
from datasets.splits import filter_records_by_split, split_manifest_digest, summarize_splits
from datasets.tongue_dataset import (
    build_effective_segmentation_dataset_config, build_segmentation_records, load_project_config,
)
from datasets.transforms import build_basic_transform, preprocessing_digest, restore_mask_to_original
from models.roi_emphasis import save_segmentation_visualizations
from trainers import SegmentationTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict tongue masks and export visualization artifacts.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", type=str, default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--image-path", type=Path, default=None)
    parser.add_argument("--save-json", type=Path, default=None)
    return parser.parse_args()


def _resolve_path(project_root: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None

    path = Path(value)
    return path if path.is_absolute() else project_root / path


def resolve_output_dir(config: dict[str, Any], project_root: Path, override: Path | None = None) -> Path:
    if override is not None:
        return _resolve_path(project_root, override) or project_root

    visualization_config = config.get("segmentation_visualization", {})
    configured_output_dir = visualization_config.get("output_dir")
    if configured_output_dir:
        return _resolve_path(project_root, configured_output_dir) or project_root / "outputs" / "segmentation" / "visualizations"

    segmentation_output_dir = config.get("segmentation", {}).get("output_dir", "outputs/segmentation")
    return (_resolve_path(project_root, segmentation_output_dir) or project_root / "outputs" / "segmentation") / "visualizations"


def resolve_checkpoint_path(
    config: dict[str, Any],
    project_root: Path,
    checkpoint: Path | None = None,
) -> Path:
    if checkpoint is not None:
        resolved_checkpoint = _resolve_path(project_root, checkpoint)
        if resolved_checkpoint is None or not resolved_checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return resolved_checkpoint

    segmentation_output_dir = _resolve_path(
        project_root,
        config.get("segmentation", {}).get("output_dir", "outputs/segmentation"),
    ) or project_root / "outputs" / "segmentation"
    candidates = [
        segmentation_output_dir / "checkpoints" / "segmentation_best.pt",
        segmentation_output_dir / "checkpoints" / "segmentation_last.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "No segmentation checkpoint was found. Use --checkpoint to specify one explicitly."
    )


def build_prediction_records(
    config: dict[str, Any],
    *,
    project_root: Path,
    split: str = "all",
    limit: int | None = None,
    image_path: Path | None = None,
) -> list[DatasetRecord]:
    if image_path is not None:
        resolved_image_path = _resolve_path(project_root, image_path)
        if resolved_image_path is None or not resolved_image_path.exists():
            raise FileNotFoundError(f"Input image not found: {image_path}")
        return [
            DatasetRecord(
                image_id=resolved_image_path.stem,
                image_path=resolved_image_path,
                split="input",
                meta={"source": "direct_input"},
            )
        ]

    dataset_config = build_effective_segmentation_dataset_config(config)
    records = build_segmentation_records(dataset_config, project_root)
    records = filter_records_by_split(records, split)
    records = [record for record in records if record.image_path is not None and record.image_path.exists()]

    if limit is not None:
        records = records[: max(0, int(limit))]

    return records


def load_segmentation_model(
    config: dict[str, Any],
    *,
    project_root: Path,
    checkpoint_path: Path,
    device_override: str | None = None,
    require_matching_split: bool = False,
) -> SegmentationTrainer:
    trainer_config = copy.deepcopy(config)
    if device_override is not None:
        trainer_config.setdefault("runtime", {})["device"] = device_override

    trainer = SegmentationTrainer(trainer_config, project_root=project_root)
    checkpoint = torch.load(checkpoint_path, map_location=trainer.device)
    expected_split = split_manifest_digest(config, project_root)
    if expected_split and (
        checkpoint.get("split_manifest_sha256") != expected_split
        or checkpoint.get("preprocessing_sha256") != preprocessing_digest(config)
    ):
        if require_matching_split:
            raise ValueError(
                "Validation/test predictions require a checkpoint trained with the current "
                "frozen split manifest and preprocessing. Retrain segmentation before evaluating these splits."
            )
        warnings.warn(
            "Checkpoint was not trained with the current frozen split manifest/preprocessing. "
            "Do not use its masks/ROI for the new validation/test benchmark; retrain first.",
            RuntimeWarning,
        )
    trainer.model.load_state_dict(checkpoint["model_state_dict"])
    trainer.model.eval()
    return trainer


def predict_single_image(
    *,
    config: dict[str, Any],
    project_root: Path,
    checkpoint_path: Path,
    image_path: Path,
    output_dir: Path,
    device_override: str | None = None,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    records = build_prediction_records(
        config,
        project_root=project_root,
        image_path=image_path,
    )
    report = predict_records(
        config=config,
        project_root=project_root,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        records=records,
        device_override=device_override,
        threshold_override=threshold_override,
    )
    return report["predictions"][0]


def predict_records(
    *,
    config: dict[str, Any],
    project_root: Path,
    checkpoint_path: Path,
    output_dir: Path,
    records: list[DatasetRecord],
    device_override: str | None = None,
    threshold_override: float | None = None,
) -> dict[str, Any]:
    trainer = load_segmentation_model(
        config,
        project_root=project_root,
        checkpoint_path=checkpoint_path,
        device_override=device_override,
        require_matching_split=any(record.split in {"val", "test"} for record in records),
    )
    transform = build_basic_transform(config, task='segmentation')
    segmentation_config = config.get("segmentation", {})
    visualization_config = config.get("segmentation_visualization", {})
    roi_config = config.get("roi_emphasis", {})
    threshold = float(threshold_override if threshold_override is not None else segmentation_config.get("threshold", 0.5))

    predictions: list[dict[str, Any]] = []
    for record in records:
        if record.image_path is None:
            continue

        with Image.open(record.image_path) as image_handle:
            original_image = image_handle.convert("RGB")

        transformed_sample = transform({"image": original_image})
        input_tensor = transformed_sample["image"].unsqueeze(0).to(trainer.device)

        with torch.no_grad():
            logits = trainer.model(input_tensor)["logits"]
            if logits.shape[-2:] != input_tensor.shape[-2:]:
                logits = nn.functional.interpolate(
                    logits,
                    size=input_tensor.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            probabilities = torch.sigmoid(logits)
            predicted_mask = (probabilities >= threshold).to(dtype=torch.float32).squeeze(0).cpu()
            predicted_mask = restore_mask_to_original(predicted_mask, transformed_sample["spatial"])

        output_image_id = record.image_id if record.split in (None, "", "input") else f"{record.split}_{record.image_id}"
        saved_paths = save_segmentation_visualizations(
            original_image=original_image,
            predicted_mask=predicted_mask,
            output_dir=output_dir,
            image_id=output_image_id,
            save_original=bool(visualization_config.get("save_original", True)),
            save_mask=bool(visualization_config.get("save_mask", True)),
            save_overlay=bool(visualization_config.get("save_overlay", True)),
            save_roi_emphasis=bool(visualization_config.get("save_roi_emphasis", roi_config.get("save_image", True))),
            overlay_alpha=float(visualization_config.get("overlay_alpha", 0.4)),
            background_color=roi_config.get("background_color", [255, 255, 255]),
            stable_filenames=bool(visualization_config.get("stable_filenames", True)),
        )

        predictions.append(
            {
                "image_id": record.image_id,
                "output_image_id": output_image_id,
                "split": record.split,
                "source_image_path": str(record.image_path),
                "threshold": threshold,
                "artifacts": saved_paths,
            }
        )

    report = {
        "status": "completed",
        "prediction_mode": "segmentation_visualization",
        "checkpoint_path": str(checkpoint_path),
        "device": str(trainer.device),
        "threshold": threshold,
        "output_dir": str(output_dir),
        "num_images": len(predictions),
        "split_summary": summarize_splits(records),
        "predictions": predictions,
    }
    return report


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    project_root = ROOT
    config = load_project_config(config_path)
    checkpoint_path = resolve_checkpoint_path(config, project_root, args.checkpoint)
    output_dir = resolve_output_dir(config, project_root, args.output_dir)
    records = build_prediction_records(
        config,
        project_root=project_root,
        split=args.split,
        limit=args.limit,
        image_path=args.image_path,
    )

    report = predict_records(
        config=config,
        project_root=project_root,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        records=records,
        device_override=args.device,
        threshold_override=args.threshold,
    )

    save_json_path = args.save_json or (output_dir / "prediction_report.json")
    save_json_path = _resolve_path(project_root, save_json_path) or output_dir / "prediction_report.json"
    save_json_path.parent.mkdir(parents=True, exist_ok=True)
    save_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = {
        "status": report["status"],
        "prediction_mode": report["prediction_mode"],
        "checkpoint_path": report["checkpoint_path"],
        "device": report["device"],
        "num_images": report["num_images"],
        "output_dir": report["output_dir"],
        "report_path": str(save_json_path),
    }
    if report["predictions"]:
        summary["sample_artifacts"] = report["predictions"][0]["artifacts"]
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
