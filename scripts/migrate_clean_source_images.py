"""Replace annotation-overlay BMP inputs with original images without changing splits."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.splits import image_hashes, read_split_manifest
from datasets.tongue_dataset import load_project_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--backup-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_project_config(args.config)
    registry = ROOT / config["dataset"]["split_manifest"]
    classification = ROOT / config["classification"]["labels_manifest"]
    rows = read_split_manifest(registry, ROOT)
    with classification.open(encoding="utf-8-sig", newline="") as handle:
        classification_rows = list(csv.DictReader(handle))
    canonical = ROOT / config["dataset"]["fixed_splits"]["bmp_image_dir"]
    changes = []
    for row in rows:
        if not row["group_id"].startswith("bmp_"):
            continue
        replacement = canonical / (row["group_id"].removeprefix("bmp_") + ".bmp")
        with Image.open(ROOT / row["image_path"]) as old, Image.open(replacement) as clean:
            if old.size != clean.size:
                raise ValueError(f"Source size changed: {replacement}")
        path = replacement.relative_to(ROOT).as_posix()
        if row["image_path"] != path:
            changes.append({"group_id": row["group_id"], "old_path": row["image_path"], "new_path": path,
                            "split": row["split"]})
            row["image_path"] = path
            row["sha256"], row["pixel_sha256"] = image_hashes(replacement)
    if not changes:
        print(json.dumps({"status": "already_using_clean_sources"}))
        return
    for row in classification_rows:
        if row["source_type"] == "bmp":
            row["image_path"] = (canonical / (row["original_image_id"] + ".bmp")).relative_to(ROOT).as_posix()
    args.backup_dir.mkdir(parents=True, exist_ok=True)
    for path in (registry, classification):
        backup = args.backup_dir / path.name
        if backup.exists():
            raise FileExistsError(f"Refusing to overwrite migration backup: {backup}")
        shutil.copy2(path, backup)
    for path, entries in ((registry, rows), (classification, classification_rows)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    read_split_manifest(registry, ROOT)
    report = {"bmp_sources_updated": len(changes), "split_membership_changed": False, "changes": changes}
    (args.backup_dir / "migration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "changes"}))


if __name__ == "__main__":
    main()
