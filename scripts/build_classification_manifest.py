from __future__ import annotations

import argparse
import csv
import json
import posixpath
import re
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

XLSX_MAIN_NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
XLSX_REL_NS = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
XLSX_DOC_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

MANIFEST_COLUMNS = [
    "sample_id",
    "source_type",
    "source_sheet",
    "original_image_id",
    "image_path",
    "label_raw",
    "label_id",
    "split",
]

DEFAULT_LABEL_ORDER = [
    "平和",
    "氣虛",
    "陽虛",
    "陰虛",
    "痰濕",
    "濕熱",
    "血瘀",
    "氣鬱",
]
INVALID_LABELS = {"", "x", "nan", "none", "null", "#n/a"}
DEFAULT_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
DEFAULT_BMP_SHEET = "300"
DEFAULT_JPG_SHEET = "375(303)"


@dataclass(frozen=True)
class SheetTable:
    name: str
    columns: list[str]
    rows: list[dict[str, str]]


@dataclass(frozen=True)
class SourceSpec:
    sheet_name: str
    source_type: str
    image_dir_candidates: tuple[str, ...]


def normalize_cell_value(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def ascii_safe(value: Any) -> str:
    return str(value).encode("unicode_escape").decode("ascii")


def normalize_image_id(value: Any) -> str:
    image_id = normalize_cell_value(value)
    if not image_id:
        return ""
    path = Path(image_id)
    return path.stem if path.suffix else image_id


def _xlsx_node_text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return "".join(node.itertext()).strip()


def _xlsx_column_index(cell_reference: str) -> int | None:
    match = re.match(r"([A-Z]+)", cell_reference or "")
    if match is None:
        return None

    index = 0
    for character in match.group(1):
        index = index * 26 + (ord(character) - ord("A") + 1)
    return index - 1


def _xlsx_target_path(target: str) -> str:
    normalized = target.replace("\\", "/").lstrip("/")
    if normalized.startswith("xl/"):
        return posixpath.normpath(normalized)
    return posixpath.normpath(posixpath.join("xl", normalized))


def _read_xlsx_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []

    return [_xlsx_node_text(shared_item) for shared_item in root.findall("a:si", XLSX_MAIN_NS)]


def _read_xlsx_sheet_rows(
    archive: zipfile.ZipFile,
    sheet_path: str,
    shared_strings: list[str],
) -> list[list[str]]:
    root = ET.fromstring(archive.read(_xlsx_target_path(sheet_path)))
    parsed_rows: list[list[str]] = []

    for row in root.findall(".//a:sheetData/a:row", XLSX_MAIN_NS):
        values_by_column: dict[int, str] = {}
        max_column_index = -1

        for cell in row.findall("a:c", XLSX_MAIN_NS):
            column_index = _xlsx_column_index(cell.attrib.get("r", ""))
            if column_index is None:
                column_index = max_column_index + 1
            max_column_index = max(max_column_index, column_index)

            cell_type = cell.attrib.get("t")
            if cell_type == "inlineStr":
                value = _xlsx_node_text(cell.find("a:is", XLSX_MAIN_NS))
            else:
                raw_node = cell.find("a:v", XLSX_MAIN_NS)
                raw_value = raw_node.text if raw_node is not None else ""
                if raw_value and cell_type == "s":
                    value = shared_strings[int(raw_value)]
                else:
                    value = raw_value

            values_by_column[column_index] = normalize_cell_value(value)

        if max_column_index >= 0:
            row_values = [values_by_column.get(index, "") for index in range(max_column_index + 1)]
            if any(row_values):
                parsed_rows.append(row_values)

    return parsed_rows


def read_xlsx_tables(xlsx_path: Path) -> list[SheetTable]:
    with zipfile.ZipFile(xlsx_path) as archive:
        workbook_root = ET.fromstring(archive.read("xl/workbook.xml"))
        rels_root = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relationships = {
            relationship.attrib["Id"]: relationship.attrib["Target"]
            for relationship in rels_root.findall("r:Relationship", XLSX_REL_NS)
        }
        shared_strings = _read_xlsx_shared_strings(archive)

        tables: list[SheetTable] = []
        for sheet in workbook_root.findall("a:sheets/a:sheet", XLSX_MAIN_NS):
            relationship_id = sheet.attrib.get(f"{{{XLSX_DOC_REL_NS}}}id")
            sheet_name = sheet.attrib.get("name", "")
            sheet_path = relationships.get(relationship_id or "", "")
            sheet_rows = _read_xlsx_sheet_rows(archive, sheet_path, shared_strings)
            if not sheet_rows:
                tables.append(SheetTable(name=sheet_name, columns=[], rows=[]))
                continue

            columns = [normalize_cell_value(cell) for cell in sheet_rows[0]]
            rows: list[dict[str, str]] = []
            for row_index, row in enumerate(sheet_rows[1:], start=2):
                row_dict = {"__row_number__": str(row_index)}
                for column_index, column_name in enumerate(columns):
                    if not column_name:
                        continue
                    row_dict[column_name] = normalize_cell_value(
                        row[column_index] if column_index < len(row) else ""
                    )
                rows.append(row_dict)

            tables.append(SheetTable(name=sheet_name, columns=columns, rows=rows))

    return tables


def detect_image_id_column(columns: list[str], preferred_column: str | None = None) -> str | None:
    if preferred_column:
        for column in columns:
            if column.strip().lower() == preferred_column.strip().lower():
                return column

    exact_names = {"filename", "file_name", "image_id", "imageid", "id", "original_image_id"}
    for column in columns:
        normalized = column.strip().lower()
        if normalized in exact_names:
            return column
    for column in columns:
        normalized = column.strip().lower()
        if "filename" in normalized or "image" in normalized:
            return column
    return columns[0] if columns else None


def detect_label_column(columns: list[str], preferred_column: str | None = None) -> str | None:
    if preferred_column:
        for column in columns:
            if column.strip().lower() == preferred_column.strip().lower():
                return column

    preferred = ("體質", "label", "label_raw", "class", "constitution")
    for expected in preferred:
        for column in columns:
            if column.strip().lower() == expected.lower():
                return column
    for column in columns:
        normalized = column.strip().lower()
        if "label" in normalized or "class" in normalized:
            return column
    return None


def resolve_existing_file(path: Path) -> Path:
    resolved = path if path.is_absolute() else ROOT / path
    if resolved.exists():
        return resolved

    if resolved.name == "tongue_feature.xlsx":
        for fallback in (resolved.with_name("tongue_features.xlsx"), ROOT / "data" / "tongue_features.xlsx"):
            if fallback.exists():
                return fallback

    raise FileNotFoundError(f"Label workbook not found: {resolved}")


def resolve_existing_dir(candidates: tuple[str, ...]) -> Path:
    for candidate in candidates:
        path = Path(candidate)
        path = path if path.is_absolute() else ROOT / path
        if path.exists():
            return path
    first = Path(candidates[0])
    return first if first.is_absolute() else ROOT / first


def parse_image_primary_id(path: Path) -> str:
    stem = normalize_image_id(path.stem)
    roboflow_match = re.match(
        r"^(?P<image_id>.+?)_(?:jpg|jpeg|png|bmp)\.rf(?:\.|$)",
        stem,
        flags=re.IGNORECASE,
    )
    if roboflow_match:
        return normalize_image_id(roboflow_match.group("image_id"))

    exported_suffix_match = re.match(
        r"^(?P<image_id>.+?)_(?:jpg|jpeg|png|bmp)$",
        stem,
        flags=re.IGNORECASE,
    )
    if exported_suffix_match:
        return normalize_image_id(exported_suffix_match.group("image_id"))

    return stem


def normalize_annotation_image_id(value: Any) -> str:
    image_id = normalize_image_id(value)
    if not image_id:
        return ""
    return parse_image_primary_id(Path(image_id))


def discover_images(
    image_dir: Path,
    image_extensions: tuple[str, ...],
) -> tuple[dict[str, Path], set[str], dict[str, list[Path]]]:
    exact_stems: dict[str, Path] = {}
    primary_ids: dict[str, Path] = {}
    duplicate_primary_ids: dict[str, list[Path]] = {}
    image_original_ids: set[str] = set()

    if not image_dir.exists():
        return {}, image_original_ids, duplicate_primary_ids

    for path in sorted(image_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in image_extensions:
            continue
        exact_stem = normalize_image_id(path.stem)
        primary_id = parse_image_primary_id(path)
        exact_stems.setdefault(exact_stem, path)
        if primary_id in primary_ids:
            duplicate_primary_ids.setdefault(primary_id, [primary_ids[primary_id]]).append(path)
        else:
            primary_ids[primary_id] = path
        image_original_ids.add(primary_id)

    images_by_key = dict(primary_ids)
    images_by_key.update(exact_stems)
    return images_by_key, image_original_ids, duplicate_primary_ids


def is_invalid_label(label_raw: str, label_order: tuple[str, ...]) -> tuple[bool, str | None]:
    normalized = normalize_cell_value(label_raw).lower()
    if normalized in {"", "nan", "none", "null"}:
        return True, "empty_or_nan"
    if normalized == "x":
        return True, "x"
    if normalized.startswith("#"):
        return True, "invalid"
    if label_raw not in label_order:
        return True, "invalid"
    return False, None


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def build_label_mapping(labels: list[str], label_order: tuple[str, ...]) -> dict[str, int]:
    _ = labels
    return {label: index for index, label in enumerate(label_order)}


def source_specs(args: argparse.Namespace) -> list[SourceSpec]:
    bmp_candidates = tuple(
        candidate for candidate in [args.bmp_image_dir, "data/image_bmp", "data/images_bmp"] if candidate
    )
    jpg_candidates = tuple(
        candidate for candidate in [args.jpg_image_dir, "data/image_jpg", "data/images_jpg"] if candidate
    )
    return [
        SourceSpec(args.bmp_sheet, "bmp", bmp_candidates),
        SourceSpec(args.jpg_sheet, "jpg", jpg_candidates),
    ]


def _load_yaml_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}

    resolved_config = config_path if config_path.is_absolute() else ROOT / config_path
    if not resolved_config.exists():
        raise FileNotFoundError(f"Config file not found: {resolved_config}")

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required when --config is provided.") from exc

    loaded = yaml.safe_load(resolved_config.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _config_get(config: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    current: Any = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _resolve_project_path(path: Path | str | None) -> Path | None:
    if path is None:
        return None
    resolved = path if isinstance(path, Path) else Path(path)
    return resolved if resolved.is_absolute() else ROOT / resolved


def _resolve_dataset_path(dataset_root: Path, path: Path | str | None) -> Path | None:
    if path is None:
        return None
    resolved = path if isinstance(path, Path) else Path(path)
    if resolved.is_absolute():
        return resolved
    if resolved.parts and resolved.parts[0] == dataset_root.name:
        return ROOT / resolved
    return dataset_root / resolved


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    config = _load_yaml_config(args.config)
    dataset_root = _resolve_project_path(_config_get(config, ("dataset", "root"), "data"))
    if dataset_root is None:
        dataset_root = ROOT / "data"

    if args.xlsx is None:
        labels_file = _config_get(config, ("dataset", "labels_file"), "tongue_features.xlsx")
        args.xlsx = _resolve_dataset_path(dataset_root, labels_file)
    else:
        args.xlsx = _resolve_project_path(args.xlsx)

    if args.output is None:
        args.output = _resolve_project_path(
            _config_get(config, ("classification", "labels_manifest"), "data/classification_manifest.csv")
        )
    else:
        args.output = _resolve_project_path(args.output)

    if args.label_map_output is None:
        args.label_map_output = _resolve_project_path(
            _config_get(config, ("classification", "label_map_file"), "data/classification_label_map.json")
        )
    else:
        args.label_map_output = _resolve_project_path(args.label_map_output)

    if args.image_id_column is None:
        args.image_id_column = (
            _config_get(config, ("classification", "labels", "image_id_column"))
            or _config_get(config, ("dataset", "image_id_column"))
        )

    if args.label_column is None:
        args.label_column = (
            _config_get(config, ("classification", "labels", "primary_label_column"))
            or _config_get(config, ("dataset", "label_column"))
        )

    if args.label_order is None:
        config_label_order = _config_get(config, ("classification", "labels", "class_names"))
        args.label_order = config_label_order if config_label_order else list(DEFAULT_LABEL_ORDER)

    args.label_order = tuple(
        normalize_cell_value(label)
        for label in args.label_order
        if normalize_cell_value(label)
    )
    if not args.label_order:
        raise ValueError("Label order is empty. Provide classification.labels.class_names or --label-order.")

    if args.image_extensions is None:
        config_extensions = _config_get(config, ("dataset", "image_extensions"))
        args.image_extensions = config_extensions if config_extensions else list(DEFAULT_IMAGE_EXTENSIONS)

    args.image_extensions = tuple(
        extension.lower() if str(extension).startswith(".") else f".{str(extension).lower()}"
        for extension in args.image_extensions
    )
    args.bmp_sheet = args.bmp_sheet or DEFAULT_BMP_SHEET
    args.jpg_sheet = args.jpg_sheet or DEFAULT_JPG_SHEET
    args.config_data = config
    if args.bmp_image_dir is None:
        args.bmp_image_dir = _config_get(config, ("dataset", "fixed_splits", "bmp_image_dir"))
    return args


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    xlsx_path = resolve_existing_file(args.xlsx)
    tables = read_xlsx_tables(xlsx_path)
    tables_by_name = {table.name: table for table in tables}

    print("Workbook sheets and detected columns:")
    for table in tables:
        print(f"- {ascii_safe(table.name)}: {[ascii_safe(column) for column in table.columns]}")

    pending_rows: list[dict[str, str]] = []
    sheet_stats: dict[str, dict[str, Any]] = {}
    source_ids_by_type: dict[str, set[str]] = {}
    all_valid_labels: list[str] = []

    for spec in source_specs(args):
        if spec.sheet_name not in tables_by_name:
            raise ValueError(f"Required sheet not found: {spec.sheet_name}")

        table = tables_by_name[spec.sheet_name]
        image_id_column = detect_image_id_column(table.columns, args.image_id_column)
        label_column = detect_label_column(table.columns, args.label_column)
        if image_id_column is None or label_column is None:
            raise ValueError(
                f"Cannot detect image id or label column for sheet {spec.sheet_name}. "
                f"columns={table.columns}"
            )

        image_dir = resolve_existing_dir(spec.image_dir_candidates)
        images_by_key, image_original_ids, duplicate_primary_ids = discover_images(
            image_dir,
            args.image_extensions,
        )
        source_ids_by_type[spec.source_type] = image_original_ids

        stats = {
            "source_type": spec.source_type,
            "image_dir": relative_path(image_dir),
            "columns": table.columns,
            "image_id_column": image_id_column,
            "label_column": label_column,
            "rows_read": len(table.rows),
            "matched_images": 0,
            "missing_images": 0,
            "images_without_annotations": 0,
            "duplicate_image_ids": {
                "count": len(duplicate_primary_ids),
                "examples": {
                    image_id: [relative_path(path) for path in paths[:5]]
                    for image_id, paths in list(sorted(duplicate_primary_ids.items()))[:10]
                },
            },
            "filtered_labels": {"x": 0, "empty_or_nan": 0, "invalid": 0},
        }
        annotated_ids: set[str] = set()

        for row_index, row in enumerate(table.rows, start=1):
            original_image_id = normalize_annotation_image_id(row.get(image_id_column))
            if not original_image_id:
                original_image_id = normalize_annotation_image_id(row.get("__row_number__")) or str(row_index)
            annotated_ids.add(original_image_id)

            image_path = images_by_key.get(original_image_id)
            if image_path is None:
                stats["missing_images"] += 1
                continue
            stats["matched_images"] += 1

            label_raw = normalize_cell_value(row.get(label_column))
            invalid, reason = is_invalid_label(label_raw, args.label_order)
            if invalid:
                stats["filtered_labels"][reason or "invalid"] += 1
                continue

            all_valid_labels.append(label_raw)
            pending_rows.append(
                {
                    "sample_id": f"{spec.source_type}_{original_image_id}",
                    "source_type": spec.source_type,
                    "source_sheet": spec.sheet_name,
                    "original_image_id": original_image_id,
                    "image_path": relative_path(image_path),
                    "label_raw": label_raw,
                    "split": normalize_cell_value(row.get(args.split_column)) or args.default_split,
                }
            )

        stats["images_without_annotations"] = len(image_original_ids.difference(annotated_ids))
        sheet_stats[spec.sheet_name] = stats

    label_to_id = build_label_mapping(all_valid_labels, args.label_order)
    manifest_rows = [
        {**row, "label_id": str(label_to_id[row["label_raw"]])}
        for row in pending_rows
    ]
    label_counts = Counter(row["label_raw"] for row in manifest_rows)
    split_manifest = _config_get(args.config_data, ("dataset", "split_manifest"))
    if split_manifest:
        from datasets.base_dataset import DatasetRecord
        from datasets.splits import apply_fixed_splits
        assigned = apply_fixed_splits(
            [DatasetRecord(image_id=row["sample_id"], image_path=ROOT / row["image_path"])
             for row in manifest_rows],
            _resolve_project_path(split_manifest), ROOT,
        )
        for row, record in zip(manifest_rows, assigned):
            row["split"] = record.split
    sample_id_counts = Counter(row["sample_id"] for row in manifest_rows)
    image_path_counts = Counter(row["image_path"] for row in manifest_rows)
    duplicate_sample_ids = sorted(sample_id for sample_id, count in sample_id_counts.items() if count > 1)
    duplicate_image_paths = sorted(image_path for image_path, count in image_path_counts.items() if count > 1)
    filtered_labels_total = Counter()
    missing_images_total = 0
    images_without_annotations_total = 0
    for stats in sheet_stats.values():
        filtered_labels_total.update(stats["filtered_labels"])
        missing_images_total += int(stats["missing_images"])
        images_without_annotations_total += int(stats["images_without_annotations"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    label_map = {
        "task_type": "single_label_multiclass",
        "num_classes": len(label_to_id),
        "label_to_id": label_to_id,
        "id_to_label": {str(label_id): label for label, label_id in label_to_id.items()},
        "class_counts": {label: label_counts.get(label, 0) for label in label_to_id},
        "source_xlsx": relative_path(xlsx_path),
        "source_sheets": {spec.sheet_name: spec.source_type for spec in source_specs(args)},
        "invalid_labels": sorted(INVALID_LABELS),
        "image_id_matching": "exact original_image_id or exact Roboflow primary id only",
    }

    args.label_map_output.parent.mkdir(parents=True, exist_ok=True)
    args.label_map_output.write_text(
        json.dumps(label_map, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    overlap_ids = sorted(source_ids_by_type.get("jpg", set()).intersection(source_ids_by_type.get("bmp", set())))
    summary = {
        "source_xlsx": relative_path(xlsx_path),
        "manifest": relative_path(args.output),
        "label_map": relative_path(args.label_map_output),
        "num_manifest_rows": len(manifest_rows),
        "sheet_stats": sheet_stats,
        "missing_images_total": missing_images_total,
        "images_without_annotations_total": images_without_annotations_total,
        "filtered_labels_total": dict(filtered_labels_total),
        "duplicate_sample_ids": {
            "count": len(duplicate_sample_ids),
            "examples": duplicate_sample_ids[:20],
        },
        "duplicate_image_paths": {
            "count": len(duplicate_image_paths),
            "examples": duplicate_image_paths[:20],
        },
        "label_to_id": label_to_id,
        "class_counts": {label: label_counts.get(label, 0) for label in label_to_id},
        "jpg_bmp_duplicate_original_image_ids": {
            "has_duplicates": bool(overlap_ids),
            "count": len(overlap_ids),
            "examples": overlap_ids[:20],
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build classification manifest from tongue feature xlsx.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--xlsx", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--label-map-output",
        type=Path,
        default=None,
    )
    parser.add_argument("--bmp-image-dir", type=str, default=None)
    parser.add_argument("--jpg-image-dir", type=str, default=None)
    parser.add_argument("--bmp-sheet", type=str, default=None)
    parser.add_argument("--jpg-sheet", type=str, default=None)
    parser.add_argument("--image-id-column", type=str, default=None)
    parser.add_argument("--label-column", type=str, default=None)
    parser.add_argument("--label-order", nargs="+", default=None)
    parser.add_argument("--image-extensions", nargs="+", default=None)
    parser.add_argument("--split-column", type=str, default="split")
    parser.add_argument("--default-split", type=str, default="train")
    return apply_config_defaults(parser.parse_args())


def main() -> int:
    build_manifest(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
