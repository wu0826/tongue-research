from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from random import Random
from typing import Any
import xml.etree.ElementTree as ET

import yaml
from PIL import Image

from .base_dataset import BaseTongueDataset, DatasetRecord, SampleDict
from .splits import apply_fixed_splits, filter_records_by_split, read_split_manifest
from .transforms import build_basic_transform

_XLSX_MAIN_NS = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_XLSX_REL_NS = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}
_XLSX_DOC_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def load_project_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def build_effective_dataset_config(config: dict[str, Any]) -> dict[str, Any]:
    dataset_config = dict(config.get("dataset", {}) or {})
    classification_config = config.get("classification", {}) or {}
    classification_labels = classification_config.get("labels", {}) or {}

    if classification_config.get("labels_manifest") is not None:
        dataset_config["classification_manifest"] = classification_config.get("labels_manifest")
    if classification_config.get("label_map_file") is not None:
        dataset_config["classification_label_map_file"] = classification_config.get("label_map_file")

    if classification_labels:
        existing_label_config = dataset_config.get("classification_labels", {}) or {}
        merged_label_config = {**classification_labels, **existing_label_config}
        dataset_config["classification_labels"] = merged_label_config

        if merged_label_config.get("sheet") is not None:
            dataset_config.setdefault("labels_sheet", merged_label_config.get("sheet"))
        if merged_label_config.get("image_id_column") is not None:
            dataset_config.setdefault("image_id_column", merged_label_config.get("image_id_column"))
        if merged_label_config.get("primary_label_column") is not None:
            dataset_config.setdefault("label_column", merged_label_config.get("primary_label_column"))

    return dataset_config


def build_effective_segmentation_dataset_config(config: dict[str, Any]) -> dict[str, Any]:
    dataset_config = dict(config.get("dataset", {}) or {})
    segmentation_config = config.get("segmentation", {}) or {}
    segmentation_dataset = segmentation_config.get("dataset", {}) or {}

    dataset_config.update(segmentation_dataset)
    dataset_config.pop("classification_manifest", None)
    dataset_config.pop("classification_label_map_file", None)
    dataset_config.pop("classification_labels", None)
    dataset_config["labels_file"] = None
    dataset_config["labels_sheet"] = None
    dataset_config["image_path_column"] = None
    dataset_config["mask_path_column"] = None
    dataset_config["test_image_dir"] = None
    dataset_config["test_mask_dir"] = None
    dataset_config["load_masks"] = True
    return dataset_config


def resolve_project_path(project_root: Path, value: str | Path | None) -> Path | None:
    if not value:
        return None

    path = Path(value)
    return path if path.is_absolute() else project_root / path


def resolve_path(root: Path, value: str | None) -> Path | None:
    if not value:
        return None

    path = Path(value)
    return path if path.is_absolute() else root / path


def normalize_cell_value(value: Any) -> str | None:
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    return text


def normalize_image_id(value: Any) -> str:
    image_id = normalize_cell_value(value) or ""
    if image_id.endswith(".0") and image_id[:-2].isdigit():
        image_id = image_id[:-2]

    path = Path(image_id)
    if path.suffix:
        image_id = path.stem

    return image_id


def discover_images(image_dir: Path | None, image_extensions: list[str]) -> dict[str, Path]:
    if image_dir is None or not image_dir.exists():
        return {}

    extensions = {suffix.lower() for suffix in image_extensions}
    discovered: dict[str, Path] = {}

    for path in sorted(image_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            discovered[normalize_image_id(path.stem)] = path

    return discovered


def _xlsx_node_text(node: ET.Element | None) -> str | None:
    if node is None:
        return None
    return "".join(node.itertext())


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
        return normalized
    return f"xl/{normalized}"


def _read_xlsx_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []

    return [
        _xlsx_node_text(shared_item) or ""
        for shared_item in root.findall("a:si", _XLSX_MAIN_NS)
    ]


def _read_xlsx_sheet_rows(
    archive: zipfile.ZipFile,
    sheet_path: str,
    shared_strings: list[str],
) -> list[list[str | None]]:
    root = ET.fromstring(archive.read(_xlsx_target_path(sheet_path)))
    parsed_rows: list[list[str | None]] = []

    for row in root.findall(".//a:sheetData/a:row", _XLSX_MAIN_NS):
        values_by_column: dict[int, str | None] = {}
        max_column_index = -1

        for cell in row.findall("a:c", _XLSX_MAIN_NS):
            column_index = _xlsx_column_index(cell.attrib.get("r", ""))
            if column_index is None:
                column_index = max_column_index + 1
            max_column_index = max(max_column_index, column_index)

            cell_type = cell.attrib.get("t")
            if cell_type == "inlineStr":
                value = _xlsx_node_text(cell.find("a:is", _XLSX_MAIN_NS))
            else:
                raw_node = cell.find("a:v", _XLSX_MAIN_NS)
                raw_value = raw_node.text if raw_node is not None else None
                if raw_value is not None and cell_type == "s":
                    value = shared_strings[int(raw_value)]
                else:
                    value = raw_value

            values_by_column[column_index] = normalize_cell_value(value)

        if max_column_index >= 0:
            parsed_rows.append(
                [values_by_column.get(index) for index in range(max_column_index + 1)]
            )

    return parsed_rows


def _load_xlsx_label_rows(labels_file: Path, sheet_name: str | None = None) -> list[dict[str, str]]:
    with zipfile.ZipFile(labels_file) as archive:
        workbook_root = ET.fromstring(archive.read("xl/workbook.xml"))
        rels_root = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        relationships = {
            relationship.attrib["Id"]: relationship.attrib["Target"]
            for relationship in rels_root.findall("r:Relationship", _XLSX_REL_NS)
        }
        sheets = []
        for sheet in workbook_root.findall("a:sheets/a:sheet", _XLSX_MAIN_NS):
            relationship_id = sheet.attrib.get(f"{{{_XLSX_DOC_REL_NS}}}id")
            sheets.append(
                {
                    "name": sheet.attrib.get("name", ""),
                    "path": relationships.get(relationship_id or "", ""),
                }
            )

        if not sheets:
            return []

        selected_sheet = sheets[0]
        if sheet_name:
            selected_sheet = next(
                (sheet for sheet in sheets if sheet["name"] == sheet_name),
                selected_sheet,
            )

        shared_strings = _read_xlsx_shared_strings(archive)
        sheet_rows = _read_xlsx_sheet_rows(
            archive,
            selected_sheet["path"],
            shared_strings,
        )

    non_empty_rows = [
        row for row in sheet_rows if any(normalize_cell_value(cell) is not None for cell in row)
    ]
    if not non_empty_rows:
        return []

    header = [normalize_cell_value(cell) or "" for cell in non_empty_rows[0]]
    rows: list[dict[str, str]] = []
    for row in non_empty_rows[1:]:
        row_dict: dict[str, str] = {}
        for index, column_name in enumerate(header):
            if not column_name:
                continue
            row_dict[column_name] = normalize_cell_value(row[index] if index < len(row) else None) or ""
        rows.append(row_dict)

    return rows


def load_label_rows(labels_file: Path | None, sheet_name: str | None = None) -> list[dict[str, str]]:
    if labels_file is None or not labels_file.exists():
        return []

    if labels_file.suffix.lower() == ".xlsx":
        return _load_xlsx_label_rows(labels_file, sheet_name=sheet_name)

    with labels_file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            {key: normalize_cell_value(value) or "" for key, value in row.items()}
            for row in reader
        ]


def load_classification_label_map(
    label_map_file: str | Path | None,
    project_root: str | Path,
) -> dict[str, Any]:
    label_map_path = resolve_project_path(Path(project_root), label_map_file)
    if label_map_path is None or not label_map_path.exists():
        return {}

    return json.loads(label_map_path.read_text(encoding="utf-8"))


def _coerce_manifest_label_id(value: Any) -> int | None:
    normalized = normalize_cell_value(value)
    if normalized is None:
        return None
    if normalized.endswith(".0") and normalized[:-2].isdigit():
        normalized = normalized[:-2]
    return int(normalized)


def load_manifest_records(
    manifest_file: Path,
    project_root: str | Path,
) -> list[DatasetRecord]:
    project_root = Path(project_root)
    records: list[DatasetRecord] = []

    with manifest_file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_index, row in enumerate(reader):
            sample_id = normalize_cell_value(row.get("sample_id")) or f"sample_{row_index:05d}"
            original_image_id = normalize_cell_value(row.get("original_image_id"))
            label_raw = normalize_cell_value(row.get("label_raw"))
            label_id = _coerce_manifest_label_id(row.get("label_id"))
            image_path = resolve_project_path(project_root, row.get("image_path"))

            records.append(
                DatasetRecord(
                    image_id=sample_id,
                    image_path=image_path,
                    mask_path=None,
                    label=label_id,
                    split=normalize_cell_value(row.get("split")),
                    meta={
                        "row_index": row_index,
                        "source": "classification_manifest",
                        "manifest_file": str(manifest_file),
                        "sample_id": sample_id,
                        "source_type": normalize_cell_value(row.get("source_type")),
                        "source_sheet": normalize_cell_value(row.get("source_sheet")),
                        "original_image_id": original_image_id,
                        "raw_label": label_raw,
                        "label_name": label_raw,
                        "label_index": label_id,
                        "label_status": "mapped" if label_id is not None else "missing",
                    },
                )
            )

    return records


def _classification_label_config(dataset_config: dict[str, Any]) -> dict[str, Any]:
    label_config = dataset_config.get("classification_labels", {}) or {}
    return label_config if isinstance(label_config, dict) else {}


def _encode_primary_label(
    raw_label: Any,
    label_config: dict[str, Any],
) -> tuple[str | int | None, dict[str, Any]]:
    label_name = normalize_cell_value(raw_label)
    metadata: dict[str, Any] = {
        "raw_label": label_name,
        "label_name": label_name,
        "label_index": None,
        "label_status": "missing" if label_name is None else "raw",
    }

    if label_name is None:
        return None, metadata

    ignore_labels = {str(value) for value in label_config.get("ignore_labels", [])}
    if label_name in ignore_labels:
        metadata["label_status"] = "ignored"
        return None, metadata

    class_names = [str(value) for value in label_config.get("class_names", [])]
    if not class_names:
        return label_name, metadata

    label_to_index = {name: index for index, name in enumerate(class_names)}
    if label_name not in label_to_index:
        metadata["label_status"] = "unmapped"
        return None, metadata

    label_index = label_to_index[label_name]
    metadata["label_index"] = label_index
    metadata["label_status"] = "mapped"
    return label_index, metadata


def _coerce_binary_label(value: Any) -> int | None:
    normalized = (normalize_cell_value(value) or "").lower()
    if normalized in {"1", "1.0", "true", "yes", "y"}:
        return 1
    if normalized in {"0", "0.0", "false", "no", "n"}:
        return 0
    return None


def _build_feature_labels(
    row: dict[str, str],
    feature_columns: list[str],
) -> tuple[list[int | None] | None, dict[str, int | None]]:
    if not feature_columns:
        return None, {}

    feature_values = [_coerce_binary_label(row.get(column)) for column in feature_columns]
    return feature_values, dict(zip(feature_columns, feature_values))


def infer_mask_path(mask_dir: Path | None, image_id: str, extensions: list[str]) -> Path | None:
    if mask_dir is None:
        return None

    for suffix in extensions:
        candidate = mask_dir / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate

    return mask_dir / f"{image_id}{extensions[0]}" if extensions else None


def build_discovered_records(
    image_dir: Path | None,
    mask_dir: Path | None,
    image_extensions: list[str],
    load_masks: bool,
    split: str | None = None,
) -> list[DatasetRecord]:
    discovered_images = discover_images(image_dir, image_extensions)

    return [
        DatasetRecord(
            image_id=image_id,
            image_path=image_path,
            mask_path=infer_mask_path(mask_dir, image_id, image_extensions)
            if load_masks and mask_dir is not None
            else None,
            split=split,
            meta={"source": "image_discovery", "discovered_split": split},
        )
        for image_id, image_path in discovered_images.items()
    ]


def build_segmentation_records(
    dataset_config: dict[str, Any],
    project_root: Path,
) -> list[DatasetRecord]:
    split_manifest = resolve_project_path(project_root, dataset_config.get("split_manifest"))
    if split_manifest is not None:
        return [
            DatasetRecord(
                image_id=row["group_id"], image_path=project_root / row["image_path"],
                mask_path=project_root / row["mask_path"], split=row["split"],
                meta={"source": "segmentation_dataset", "group_id": row["group_id"],
                      "split_manifest": str(split_manifest)},
            )
            for row in read_split_manifest(split_manifest, project_root) if row.get("mask_path")
        ]
    dataset_root = resolve_path(project_root, dataset_config.get("root", "data")) or project_root
    image_dir = resolve_path(dataset_root, dataset_config.get("image_dir"))
    mask_dir = resolve_path(dataset_root, dataset_config.get("mask_dir"))
    image_extensions = dataset_config.get("image_extensions", [".jpg", ".png", ".bmp"])

    discovered_images = discover_images(image_dir, image_extensions)
    discovered_masks = discover_images(mask_dir, image_extensions)
    paired_image_ids = sorted(set(discovered_images).intersection(discovered_masks))

    return [
        DatasetRecord(
            image_id=image_id,
            image_path=discovered_images[image_id],
            mask_path=discovered_masks[image_id],
            split=None,
            meta={
                "source": "segmentation_dataset",
                "image_dir": str(image_dir) if image_dir else None,
                "mask_dir": str(mask_dir) if mask_dir else None,
            },
        )
        for image_id in paired_image_ids
    ]


def build_records(dataset_config: dict[str, Any], project_root: Path) -> list[DatasetRecord]:
    manifest_file = resolve_project_path(project_root, dataset_config.get("classification_manifest"))
    if manifest_file is not None:
        if not manifest_file.exists():
            raise FileNotFoundError(f"classification manifest not found: {manifest_file}")
        records = load_manifest_records(manifest_file, project_root=project_root)
        split_manifest = resolve_project_path(project_root, dataset_config.get("split_manifest"))
        if split_manifest is not None:
            records = apply_fixed_splits(records, split_manifest, project_root)
        return records

    dataset_root = resolve_path(project_root, dataset_config.get("root", "data")) or project_root
    image_dir = resolve_path(dataset_root, dataset_config.get("image_dir"))
    mask_dir = resolve_path(dataset_root, dataset_config.get("mask_dir"))
    test_image_dir = resolve_path(dataset_root, dataset_config.get("test_image_dir"))
    test_mask_dir = resolve_path(dataset_root, dataset_config.get("test_mask_dir"))
    labels_file = resolve_path(dataset_root, dataset_config.get("labels_file"))
    label_config = _classification_label_config(dataset_config)

    image_extensions = dataset_config.get("image_extensions", [".jpg", ".png"])
    image_id_column = dataset_config.get(
        "image_id_column",
        label_config.get("image_id_column", "image_id"),
    )
    image_path_column = dataset_config.get("image_path_column")
    mask_path_column = dataset_config.get("mask_path_column")
    label_column = dataset_config.get(
        "label_column",
        label_config.get("primary_label_column", "label"),
    )
    split_column = dataset_config.get("split_column", "split")
    labels_sheet = dataset_config.get("labels_sheet", label_config.get("sheet"))
    feature_label_columns = [
        str(column) for column in label_config.get("feature_label_columns", [])
    ]

    label_rows = load_label_rows(labels_file, sheet_name=labels_sheet)

    if not label_rows:
        records = build_discovered_records(
            image_dir=image_dir,
            mask_dir=mask_dir,
            image_extensions=image_extensions,
            load_masks=dataset_config.get("load_masks", False),
            split="train" if test_image_dir is not None else None,
        )
        if test_image_dir is not None:
            records.extend(
                build_discovered_records(
                    image_dir=test_image_dir,
                    mask_dir=test_mask_dir,
                    image_extensions=image_extensions,
                    load_masks=dataset_config.get("load_masks", False),
                    split="test",
                )
            )
        return records

    discovered_images = discover_images(image_dir, image_extensions)

    records: list[DatasetRecord] = []

    for row_index, row in enumerate(label_rows):
        image_path_value = row.get(image_path_column) if image_path_column else None
        image_id = (
            normalize_image_id(row.get(image_id_column))
            or normalize_image_id(Path(image_path_value).stem if image_path_value else None)
            or f"sample_{row_index:05d}"
        )
        image_path = (
            resolve_path(dataset_root, image_path_value)
            if image_path_value
            else discovered_images.get(image_id)
        )

        mask_path_value = row.get(mask_path_column) if mask_path_column else None
        mask_path = None
        if dataset_config.get("load_masks", False):
            mask_path = (
                resolve_path(dataset_root, mask_path_value)
                if mask_path_value
                else infer_mask_path(mask_dir, image_id, image_extensions)
            )

        label_value, label_meta = _encode_primary_label(row.get(label_column), label_config)
        feature_labels, feature_label_dict = _build_feature_labels(row, feature_label_columns)

        records.append(
            DatasetRecord(
                image_id=image_id,
                image_path=image_path,
                mask_path=mask_path,
                label=label_value,
                split=row.get(split_column) if split_column else None,
                meta={
                    "row_index": row_index,
                    "source": "labels_file",
                    "labels_file": str(labels_file) if labels_file else None,
                    "labels_sheet": labels_sheet,
                    "image_id_column": image_id_column,
                    "label_column": label_column,
                    "feature_label_columns": feature_label_columns,
                    "feature_labels": feature_labels,
                    "feature_label_dict": feature_label_dict,
                    **label_meta,
                },
            )
        )

    return records


def _filter_existing_records(
    records: list[DatasetRecord],
    require_masks: bool = False,
) -> list[DatasetRecord]:
    filtered_records: list[DatasetRecord] = []

    for record in records:
        if record.image_path is None or not record.image_path.exists():
            continue
        if require_masks and (record.mask_path is None or not record.mask_path.exists()):
            continue
        filtered_records.append(record)

    return filtered_records


def _assign_split(records: list[DatasetRecord], split_name: str) -> list[DatasetRecord]:
    return [
        replace(
            record,
            split=split_name,
            meta={**record.meta, "original_split": record.split},
        )
        for record in records
    ]


def _random_validation_indices(
    records: list[DatasetRecord],
    val_split_ratio: float,
    seed: int,
) -> set[int]:
    shuffled_indices = list(range(len(records)))
    Random(seed).shuffle(shuffled_indices)

    val_count = int(round(len(records) * val_split_ratio))
    val_count = max(1, val_count)
    val_count = min(len(records) - 1, val_count)
    return set(shuffled_indices[:val_count])


def _stratified_validation_indices(
    records: list[DatasetRecord],
    val_split_ratio: float,
    seed: int,
) -> set[int] | None:
    label_to_indices: dict[Any, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if record.label is None:
            return None
        label_to_indices[record.label].append(index)

    if len(label_to_indices) < 2:
        return None

    randomizer = Random(seed)
    target_val_count = int(round(len(records) * val_split_ratio))
    target_val_count = max(1, target_val_count)
    target_val_count = min(len(records) - 1, target_val_count)

    desired_counts: dict[Any, int] = {}
    remainders: dict[Any, float] = {}
    for label, indices in label_to_indices.items():
        if len(indices) < 2:
            desired_counts[label] = 0
            remainders[label] = 0.0
            continue

        ideal_count = len(indices) * val_split_ratio
        count = int(math.floor(ideal_count))
        if ideal_count > 0:
            count = max(1, count)
        count = min(count, len(indices) - 1)
        desired_counts[label] = count
        remainders[label] = ideal_count - math.floor(ideal_count)

    current_val_count = sum(desired_counts.values())
    while current_val_count < target_val_count:
        candidates = [
            label for label, indices in label_to_indices.items()
            if desired_counts[label] < len(indices) - 1
        ]
        if not candidates:
            break
        label = max(candidates, key=lambda item: (remainders[item], len(label_to_indices[item])))
        desired_counts[label] += 1
        current_val_count += 1

    while current_val_count > target_val_count:
        candidates = [label for label, count in desired_counts.items() if count > 1]
        if not candidates:
            break
        label = min(candidates, key=lambda item: (remainders[item], len(label_to_indices[item])))
        desired_counts[label] -= 1
        current_val_count -= 1

    val_indices: set[int] = set()
    for label, indices in label_to_indices.items():
        shuffled_label_indices = list(indices)
        randomizer.shuffle(shuffled_label_indices)
        val_indices.update(shuffled_label_indices[:desired_counts[label]])

    return val_indices


def split_records_for_validation(
    records: list[DatasetRecord],
    val_split_ratio: float,
    seed: int = 42,
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    if not 0.0 < val_split_ratio < 1.0:
        raise ValueError("val_split_ratio must be between 0 and 1.")
    if len(records) < 2:
        raise ValueError("At least two records are required to create train/val splits.")

    val_indices = _stratified_validation_indices(
        records,
        val_split_ratio=val_split_ratio,
        seed=seed,
    )
    if val_indices is None:
        val_indices = _random_validation_indices(
            records,
            val_split_ratio=val_split_ratio,
            seed=seed,
        )

    train_records = [record for index, record in enumerate(records) if index not in val_indices]
    val_records = [record for index, record in enumerate(records) if index in val_indices]
    return _assign_split(train_records, "train"), _assign_split(val_records, "val")


class TongueDataset(BaseTongueDataset):
    """Minimal unified dataset loader for future segmentation and classification tasks."""

    def __init__(
        self,
        dataset_config: dict[str, Any],
        project_root: str | Path,
        split: str | None = None,
        transform: Any | None = None,
        records: list[DatasetRecord] | None = None,
        transform_config: dict[str, Any] | None = None,
    ) -> None:
        self.dataset_config = dataset_config
        self.project_root = Path(project_root)
        source_records = list(records) if records is not None else build_records(dataset_config, self.project_root)
        selected_records = filter_records_by_split(source_records, split)
        transform_source = transform_config or {"dataset": dataset_config}
        super().__init__(selected_records, transform or build_basic_transform(transform_source))
        self.split = split

    def __getitem__(self, index: int) -> SampleDict:
        record = self.get_record(index)
        sample: SampleDict = {
            "image": self._load_image(record.image_path, mode="RGB"),
            "mask": self._load_image(record.mask_path, mode="L")
            if self.dataset_config.get("load_masks", False)
            else None,
            "label": record.label,
            "raw_label": record.meta.get("raw_label"),
            "label_name": record.meta.get("label_name"),
            "label_index": record.meta.get("label_index"),
            "feature_labels": record.meta.get("feature_labels"),
            "feature_label_names": record.meta.get("feature_label_columns"),
            "image_id": record.image_id,
            "meta": {
                **record.meta,
                "split": record.split,
                "image_path": str(record.image_path) if record.image_path else None,
                "mask_path": str(record.mask_path) if record.mask_path else None,
            },
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample

    @staticmethod
    def _load_image(path: Path | None, mode: str) -> Image.Image | None:
        if path is None or not path.exists():
            return None
        with Image.open(path) as image:
            return image.convert(mode)


def build_dataset_from_config(
    config_path: str | Path,
    split: str | None = None,
    transform: Any | None = None,
) -> TongueDataset:
    config_path = Path(config_path)
    config = load_project_config(config_path)
    dataset_config = build_effective_dataset_config(config)
    project_root = config_path.resolve().parents[1]
    return TongueDataset(
        dataset_config,
        project_root=project_root,
        split=split,
        transform=transform,
        transform_config=config,
    )


def build_train_val_datasets(
    config: dict[str, Any],
    project_root: str | Path,
    val_split_ratio: float,
    seed: int = 42,
    transform: Any | None = None,
    require_masks: bool = False,
) -> tuple[TongueDataset, TongueDataset]:
    project_root = Path(project_root)
    if require_masks:
        train_transform = transform or build_basic_transform(config, training=True, task='segmentation')
        val_transform = transform or build_basic_transform(config, training=False, task='segmentation')
        dataset_config = build_effective_segmentation_dataset_config(config)
        segmentation_records = build_segmentation_records(dataset_config, project_root)
        existing_records = _filter_existing_records(segmentation_records, require_masks=True)
        if dataset_config.get("split_manifest"):
            split_train_records = filter_records_by_split(existing_records, "train")
            split_val_records = filter_records_by_split(existing_records, "val")
            if not split_train_records or not split_val_records:
                raise ValueError("Frozen segmentation manifest requires nonempty train and val splits")
        else:
            split_train_records, split_val_records = split_records_for_validation(
                existing_records, val_split_ratio=val_split_ratio, seed=seed,
            )
        return (
            TongueDataset(
                dataset_config,
                project_root=project_root,
                split=None,
                transform=train_transform,
                records=split_train_records,
                transform_config=config,
            ),
            TongueDataset(
                dataset_config,
                project_root=project_root,
                split=None,
                transform=val_transform,
                records=split_val_records,
                transform_config=config,
            ),
        )

    dataset_config = build_effective_dataset_config(config)
    train_transform = transform or build_basic_transform(config, training=True, task='classification')
    val_transform = transform or build_basic_transform(config, training=False, task='classification')
    all_records = build_records(dataset_config, project_root)
    existing_records = _filter_existing_records(all_records, require_masks=require_masks)
    train_records = filter_records_by_split(existing_records, "train")
    val_records = filter_records_by_split(existing_records, "val")

    if dataset_config.get("split_manifest") and (not train_records or not val_records):
        raise ValueError("Frozen classification manifest requires nonempty train and val splits")

    if train_records and val_records:
        return (
            TongueDataset(
                dataset_config,
                project_root=project_root,
                split=None,
                transform=train_transform,
                records=train_records,
                transform_config=config,
            ),
            TongueDataset(
                dataset_config,
                project_root=project_root,
                split=None,
                transform=val_transform,
                records=val_records,
                transform_config=config,
            ),
        )

    if not train_records:
        train_records = [
            record
            for record in existing_records
            if (record.split or "").lower() != "test"
        ]

    split_train_records, split_val_records = split_records_for_validation(
        train_records,
        val_split_ratio=val_split_ratio,
        seed=seed,
    )

    return (
        TongueDataset(
            dataset_config,
            project_root=project_root,
            split=None,
            transform=train_transform,
            records=split_train_records,
            transform_config=config,
        ),
        TongueDataset(
            dataset_config,
            project_root=project_root,
            split=None,
            transform=val_transform,
            records=split_val_records,
            transform_config=config,
        ),
    )
