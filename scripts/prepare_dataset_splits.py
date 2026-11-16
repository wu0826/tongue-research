"""Freeze existing classification splits and share them with segmentation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.splits import image_hashes, read_split_manifest
from datasets.tongue_dataset import (
    build_train_val_datasets, discover_images, load_project_config,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    args = parser.parse_args()
    config = load_project_config(args.config)
    settings = config["dataset"]["fixed_splits"]
    destination = ROOT / config["dataset"]["split_manifest"]
    if destination.exists():
        rows = read_split_manifest(destination, ROOT)
        print(json.dumps({"status": "existing_manifest_verified", "rows": len(rows)}))
        return

    # Bootstrap once from the old deterministic classification split.
    config["dataset"].pop("split_manifest")
    train, val = build_train_val_datasets(
        config, ROOT, config.get("runtime", {}).get("val_split_ratio", .1),
        config["project"].get("seed", 42),
    )
    columns = ["group_id", "image_path", "mask_path", "split", "sha256", "pixel_sha256", "mask_sha256"]
    by_pixel: dict[str, dict[str, str]] = {}

    def add(image: Path, group_id: str, split: str, mask: Path | None = None) -> None:
        file_hash, pixel_hash = image_hashes(image)
        if pixel_hash in by_pixel:
            row = by_pixel[pixel_hash]
            if row["split"] != split:
                raise ValueError(f"Existing classification split contains duplicate leakage: {image}")
            if mask:
                row["mask_path"] = mask.relative_to(ROOT).as_posix()
                row["mask_sha256"] = hashlib.sha256(mask.read_bytes()).hexdigest()
            return
        by_pixel[pixel_hash] = dict(zip(columns, [
            group_id, image.relative_to(ROOT).as_posix(),
            mask.relative_to(ROOT).as_posix() if mask else "", split,
            file_hash, pixel_hash, hashlib.sha256(mask.read_bytes()).hexdigest() if mask else "",
        ]))

    for dataset in (train, val):
        for record in dataset.records:
            add(record.image_path, record.image_id, record.split)
    extensions = config["dataset"]["image_extensions"]
    images = discover_images(ROOT / settings["bmp_image_dir"], extensions)
    masks = discover_images(ROOT / settings["bmp_mask_dir"], extensions)
    if images.keys() != masks.keys():
        raise ValueError("BMP images/masks do not align")
    for image_id, image in images.items():
        pixel_hash = image_hashes(image)[1]
        split = by_pixel[pixel_hash]["split"] if pixel_hash in by_pixel else "train"
        add(image, f"bmp_{image_id}", split, masks[image_id])
    test_images = discover_images(ROOT / settings["test_image_dir"], extensions)
    test_masks = discover_images(ROOT / settings["test_mask_dir"], extensions)
    prefix = settings.get("test_mask_prefix", "")
    if set(test_masks) != {prefix + image_id for image_id in test_images}:
        raise ValueError("External test images/masks do not align")
    for image_id, image in test_images.items():
        add(image, f"raw_test_{image_id}", "test", test_masks[prefix + image_id])
    rows = sorted(by_pixel.values(), key=lambda row: row["group_id"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    read_split_manifest(destination, ROOT)
    print(json.dumps({"rows": len(rows), "splits": dict(Counter(row["split"] for row in rows))}))


if __name__ == "__main__":
    main()
