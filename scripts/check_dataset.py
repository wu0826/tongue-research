from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from collections import Counter
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.tongue_dataset import (
    build_effective_dataset_config,
    build_records,
    build_effective_segmentation_dataset_config,
    build_segmentation_records,
    build_train_val_datasets,
    discover_images,
    load_project_config,
    resolve_path,
)
from datasets.splits import filter_records_by_split, image_hashes


def build_report(config_path: Path, split: str | None, preview: int) -> tuple[dict[str, object], list[str]]:
    config = load_project_config(config_path)
    dataset_config = build_effective_segmentation_dataset_config(config)
    dataset_root = resolve_path(ROOT, dataset_config.get("root", "data")) or ROOT
    image_dir = resolve_path(dataset_root, dataset_config.get("image_dir"))
    mask_dir = resolve_path(dataset_root, dataset_config.get("mask_dir"))
    image_extensions = dataset_config.get("image_extensions", [".jpg", ".png", ".bmp"])

    discovered_images = discover_images(image_dir, image_extensions)
    discovered_masks = discover_images(mask_dir, image_extensions)
    image_ids = set(discovered_images)
    mask_ids = set(discovered_masks)
    missing_mask_ids = sorted(image_ids.difference(mask_ids))
    missing_image_ids = sorted(mask_ids.difference(image_ids))
    paired_ids = sorted(image_ids.intersection(mask_ids))

    val_split_ratio = float(config.get("runtime", {}).get("val_split_ratio", 0.1))
    seed = int(config.get("project", {}).get("seed", 42))
    all_records = build_segmentation_records(dataset_config, ROOT)
    selected_records = all_records
    split_name = (split or "all").lower()
    if split_name == "test":
        selected_records = filter_records_by_split(all_records, "test")
        summary = {"num_records": len(selected_records), "num_labeled": 0,
                   "num_missing_images": 0, "num_missing_masks": 0,
                   "split_counts": {"test": len(selected_records)}}
    elif split_name in {"train", "val"}:
        train_dataset, val_dataset = build_train_val_datasets(
            config,
            project_root=ROOT,
            val_split_ratio=val_split_ratio,
            seed=seed,
            require_masks=True,
        )
        selected_dataset = train_dataset if split_name == "train" else val_dataset
        selected_records = selected_dataset.records
        summary = selected_dataset.summary()
    else:
        summary = {
            "num_records": len(all_records),
            "num_labeled": 0,
            "num_missing_images": 0,
            "num_missing_masks": 0,
            "split_counts": dict(Counter(record.split or "all" for record in all_records)),
        }

    issues: list[str] = []
    classification_records = build_records(build_effective_dataset_config(config), ROOT)
    pixel_splits: dict[str, set[str]] = {}
    for record in all_records + classification_records:
        pixel_hash = image_hashes(record.image_path)[1]
        pixel_splits.setdefault(pixel_hash, set()).add(record.split or "unspecified")
    leakage_count = sum(len(splits) > 1 for splits in pixel_splits.values())
    if leakage_count:
        issues.append(f"Cross-task/split duplicate images: {leakage_count}")
    dimension_mismatches = []
    for record in all_records:
        with Image.open(record.image_path) as image, Image.open(record.mask_path) as mask:
            if image.size != mask.size:
                dimension_mismatches.append(record.image_id)
    if dimension_mismatches:
        issues.append(f"Image/mask dimension mismatch: {len(dimension_mismatches)}")
    if not dataset_root.exists():
        issues.append(f"Dataset root does not exist: {dataset_root}")
    if image_dir is None or not image_dir.exists():
        issues.append(f"Image directory does not exist: {image_dir}")
    if mask_dir is None or not mask_dir.exists():
        issues.append(f"Mask directory does not exist: {mask_dir}")
    if missing_mask_ids:
        issues.append(f"Images without masks: {len(missing_mask_ids)}")
    if missing_image_ids:
        issues.append(f"Masks without images: {len(missing_image_ids)}")
    if summary["num_records"] == 0:
        issues.append("No dataset records were discovered.")
    if summary["num_missing_images"] > 0:
        issues.append(f"Records with missing images: {summary['num_missing_images']}")
    if summary["num_missing_masks"] > 0:
        issues.append(f"Records with missing masks: {summary['num_missing_masks']}")

    preview_ids = [
        selected_records[index].image_id
        for index in range(min(preview, len(selected_records)))
    ]

    report = {
        "config_path": str(config_path),
        "task": "segmentation",
        "split_manifest": config.get("dataset", {}).get("split_manifest"),
        "split_counts": dict(Counter(record.split for record in all_records)),
        "classification_split_counts": dict(Counter(record.split for record in classification_records)),
        "cross_task_cross_split_pixel_duplicates": leakage_count,
        "image_mask_dimension_mismatches": dimension_mismatches,
        "subject_level_leakage_checked": False,
        "dataset_root": str(dataset_root),
        "image_dir": str(image_dir) if image_dir else None,
        "mask_dir": str(mask_dir) if mask_dir else None,
        "split": split or "all",
        "segmentation": {
            "image_count": len(discovered_images),
            "mask_count": len(discovered_masks),
            "paired_count": len(paired_ids),
            "all_image_mask_pairs_match": not missing_mask_ids and not missing_image_ids,
            "missing_image_count": len(missing_image_ids),
            "missing_mask_count": len(missing_mask_ids),
            "missing_image_examples": missing_image_ids[:10],
            "missing_mask_examples": missing_mask_ids[:10],
        },
        "summary": summary,
        "preview_image_ids": preview_ids,
        "issues": issues,
    }
    return report, issues


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check dataset paths and minimal loader behavior.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--preview", type=int, default=5)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--save-json", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report, issues = build_report(args.config.resolve(), args.split, args.preview)

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.strict and issues:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
