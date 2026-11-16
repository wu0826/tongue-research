from __future__ import annotations

from collections import Counter
import csv
import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from PIL import Image

from .base_dataset import DatasetRecord


def image_hashes(path: Path) -> tuple[str, str]:
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        image = image.convert("RGB")
        pixel_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    return file_hash, pixel_hash


def split_manifest_digest(config: dict, project_root: Path) -> str | None:
    manifest = config.get("dataset", {}).get("split_manifest")
    return hashlib.sha256((project_root / manifest).read_bytes()).hexdigest() if manifest else None


def read_split_manifest(path: Path, project_root: Path) -> list[dict[str, str]]:
    """Validate the frozen registry before any task uses its assignments."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[str, str] = {}
    pixels: dict[str, str] = {}
    paths: set[str] = set()
    if not rows:
        raise ValueError(f"Empty split manifest: {path}")
    for row in rows:
        split = row["split"]
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid fixed split: {split}")
        if row["image_path"] in paths:
            raise ValueError(f"Duplicate manifest image path: {row['image_path']}")
        paths.add(row["image_path"])
        file_hash, pixel_hash = image_hashes(project_root / row["image_path"])
        if (file_hash, pixel_hash) != (row["sha256"], row["pixel_sha256"]):
            raise ValueError(f"Image changed since split freeze: {row['image_path']}")
        for index, key in ((groups, row["group_id"]), (pixels, pixel_hash)):
            if key in index and index[key] != split:
                raise ValueError(f"Cross-split data leakage: {key}")
            index[key] = split
        if row.get("mask_path"):
            mask_path = project_root / row["mask_path"]
            if hashlib.sha256(mask_path.read_bytes()).hexdigest() != row["mask_sha256"]:
                raise ValueError(f"Mask changed since split freeze: {mask_path}")
    return rows


def apply_fixed_splits(
    records: list[DatasetRecord], manifest_path: Path, project_root: Path,
) -> list[DatasetRecord]:
    rows = read_split_manifest(manifest_path, project_root)
    by_pixel = {row["pixel_sha256"]: row for row in rows}
    by_file = {row["sha256"]: row for row in rows}
    assigned = []
    for record in records:
        if record.image_path is None:
            raise ValueError(f"Missing image path: {record.image_id}")
        file_hash, pixel_hash = image_hashes(record.image_path)
        row = by_file.get(file_hash) or by_pixel.get(pixel_hash)
        if row is None:
            raise ValueError(f"Image absent from frozen split manifest: {record.image_path}")
        assigned.append(replace(
            record, split=row["split"],
            meta={**record.meta, "group_id": row["group_id"], "split_manifest": str(manifest_path)},
        ))
    return assigned


def filter_records_by_split(records: list[DatasetRecord], split: str | None) -> list[DatasetRecord]:
    if split in (None, "", "all"):
        return list(records)

    normalized = split.lower()
    return [record for record in records if (record.split or "").lower() == normalized]


def summarize_splits(records: Iterable[DatasetRecord]) -> dict[str, int]:
    counts = Counter((record.split or "unspecified") for record in records)
    return dict(sorted(counts.items()))
