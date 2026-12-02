"""Build and freeze the manual constitution cohort and its development folds."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from .holdout import near_pairs, perceptual_hashes


ROBOFLOW_SUFFIX = re.compile(r"_(?:jpg|jpeg|png|bmp)\.rf\.[^.]+$", re.IGNORECASE)


def file_digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_path(root, value):
    return root / Path(value).expanduser()


def binary_flag(value):
    if value in (0, 1):
        return int(value)
    if value is None or str(value).strip().casefold() in {"", "x", "unknown", "na", "n/a"}:
        return None
    raise ValueError(f"Unsupported phenotype annotation: {value!r}")


def index_images(directory):
    result = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".bmp", ".jpg", ".jpeg", ".png"}:
            continue
        image_id = ROBOFLOW_SUFFIX.sub("", path.stem).strip()
        if image_id in result:
            raise ValueError(f"Ambiguous image ID in {directory}: {image_id}")
        result[image_id] = path
    return result


def read_inputs(config, workbook_path, image_root):
    from openpyxl import load_workbook

    book = load_workbook(workbook_path, read_only=True, data_only=True)
    rows, exclusions, source_counts = [], [], {}
    image_fields = ["filename", *config["phenotypes"], "體質"]
    try:
        for sheet_name, subdir in config["sources"].items():
            sheet = iter(book[sheet_name].values)
            if list(next(sheet)[:len(image_fields)]) != image_fields:
                raise ValueError(f"Unexpected label columns in {sheet_name}")
            images = index_images(image_root / subdir)
            label_ids = set()
            matched = 0
            for row in sheet:
                if row[0] is None:
                    continue
                image_id = str(row[0]).strip()
                if image_id in label_ids:
                    raise ValueError(f"Repeated label ID in {sheet_name}: {image_id}")
                label_ids.add(image_id)
                constitution = None if row[13] is None else str(row[13]).strip()
                path = images.get(image_id)
                record = {
                    "sample_id": f"{sheet_name}:{image_id}", "source": sheet_name, "image_id": image_id,
                    "image_path": path.relative_to(image_root).as_posix() if path else None,
                    "constitution_raw": constitution, "phenotypes": [binary_flag(value) for value in row[1:13]],
                }
                if path is None:
                    exclusions.append({**record, "reason": "label_without_exact_image_id"})
                    continue
                matched += 1
                if constitution not in config["classes"]:
                    exclusions.append({**record, "reason": "unknown_or_out_of_scope_constitution"})
                    continue
                rows.append({**record, "target": config["classes"].index(constitution)})
            for image_id in sorted(images.keys() - label_ids):
                exclusions.append({
                    "source": sheet_name, "image_id": image_id,
                    "image_path": images[image_id].relative_to(image_root).as_posix(),
                    "reason": "image_without_exact_label_id",
                })
            source_counts[sheet_name] = {"images": len(images), "label_rows": len(label_ids), "matched": matched}

        rules_sheet = iter(book[config["rule_sheet"]].values)
        if list(next(rules_sheet)[2:14]) != config["phenotypes"]:
            raise ValueError("Rule phenotype columns differ from the image phenotype columns")
        rules = []
        for row in rules_sheet:
            if row[0] is None:
                continue
            flags = [binary_flag(value) for value in row[2:14]]
            if row[0] not in config["classes"] or None in flags:
                raise ValueError("Expected a complete, in-scope rule")
            rules.append({"constitution": row[0], "rule_id": str(row[1]), "flags": flags})
        if {row["constitution"] for row in rules} != set(config["classes"]):
            raise ValueError("Each configured constitution needs a rule")
    finally:
        book.close()
    return rows, exclusions, rules, source_counts


def image_signature(path):
    file_sha = file_digest(path)
    with Image.open(path) as image:
        pixels = image.convert("RGB")
        digest = hashlib.sha256(str(pixels.size).encode())
        digest.update(pixels.tobytes())
        return file_sha, digest.hexdigest(), perceptual_hashes(pixels)


def audit_images(rows, image_root, historical_root, threshold):
    paths = [image_root / row["image_path"] for row in rows]
    history = sorted(historical_root.glob("*.jpg"))
    if not history:
        raise FileNotFoundError(f"Historical image screening input unavailable: {historical_root}")
    with ThreadPoolExecutor(max_workers=4) as executor:
        signatures = list(executor.map(image_signature, paths))
        historical_signatures = list(executor.map(image_signature, history))
    hits = []
    for kind, left, right in (("cohort", signatures, signatures), ("historical", signatures, historical_signatures)):
        file_index, pixel_index = defaultdict(list), defaultdict(list)
        for index, (file_sha, pixel_sha, _) in enumerate(right):
            file_index[file_sha].append(index)
            pixel_index[pixel_sha].append(index)
        matches = {}
        for index, (file_sha, pixel_sha, _) in enumerate(left):
            for match in set(file_index[file_sha]) | set(pixel_index[pixel_sha]):
                if kind == "historical" or index < match:
                    matches[index, match] = {
                        "file_equal": file_sha == right[match][0], "pixel_equal": pixel_sha == right[match][1],
                    }
        left_hashes = [item[2] for item in left]
        right_hashes = [item[2] for item in right] if kind == "historical" else None
        for index, match, phash_distance, dhash_distance in near_pairs(left_hashes, right_hashes, threshold):
            matches.setdefault((index, match), {}).update(phash_distance=phash_distance, dhash_distance=dhash_distance)
        for (index, match), evidence in sorted(matches.items()):
            other = history[match].name if kind == "historical" else rows[match]["sample_id"]
            hits.append({"scope": kind, "sample_id": rows[index]["sample_id"], "other": other, **evidence})
    return signatures, hits, len(history)


def assign_split(rows, parameters):
    labels = np.asarray([row["target"] for row in rows])
    strata = [(row["target"], row["source"]) for row in rows]
    totals = Counter(strata)
    test_fraction, dev_fraction = parameters["test_fraction"], parameters["dev_fraction"]
    seed = parameters["seed"]
    search = StratifiedShuffleSplit(parameters["allocation_candidates"], test_size=test_fraction, random_state=seed)
    best = None
    for attempt, (development, test) in enumerate(search.split(labels, labels)):
        split = StratifiedShuffleSplit(1, test_size=dev_fraction / (1 - test_fraction), random_state=seed + attempt)
        dev_indices, val_indices = next(split.split(labels[development], labels[development]))
        train, dev = development[dev_indices], development[val_indices]
        score = 0.
        for subset, fraction in ((train, 1 - dev_fraction - test_fraction), (dev, dev_fraction), (test, test_fraction)):
            counts = Counter(strata[index] for index in subset)
            score += sum((counts[key] - total * fraction) ** 2 / total for key, total in totals.items())
        if best is None or score < best[0]:
            best = score, train, dev, test
    _, train, dev, test = best
    folds = StratifiedKFold(parameters["folds"], shuffle=True, random_state=seed)
    fold_map = {}
    for fold, (_, held) in enumerate(folds.split(labels[train], labels[train])):
        for index in train[held]:
            fold_map[int(index)] = fold
    subsets = {}
    for name, indices in (("train", train), ("dev", dev), ("test", test)):
        if set(labels[indices]) != set(labels):
            raise ValueError(f"{name} is missing a constitution class")
        subsets[name] = [
            {**rows[index], "split": name, "oof_fold": fold_map.get(index)}
            for index in sorted(indices)
        ]
    return subsets


def write_manifest_csv(path, subsets, phenotype_names):
    fields = [
        "sample_id", "source", "image_id", "image_path", "constitution_raw", "annotation_kind", "target",
        "split", "oof_fold", "sha256", "pixel_sha256", "phash", "dhash", *phenotype_names,
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rows in subsets.values():
            for row in rows:
                writer.writerow({
                    **{key: row[key] for key in fields[:-len(phenotype_names)]},
                    **dict(zip(phenotype_names, row["phenotypes"], strict=True)),
                })


def prepare_cohort(config, root):
    workbook = source_path(root, config["workbook"])
    input_hash = file_digest(workbook)
    image_root = source_path(root, config["image_root"])
    output = root / config["output_dir"] / "data"
    rows, exclusions, rules, sources = read_inputs(config, workbook, image_root)
    primary = index_images(image_root / config["sources"]["42"])
    mirror_path = image_root / config["mirrored_source"]
    mirror = index_images(mirror_path) if mirror_path.is_dir() else {}
    mirrored = sorted(key for key in mirror if key in primary and file_digest(mirror[key]) == file_digest(primary[key]))
    if len(mirrored) != len(mirror):
        raise ValueError("The mirrored 42-image directory has unexpected unique or changed files")
    signatures, hits, historical_count = audit_images(
        rows, image_root, source_path(root, config["historical_images"]), config["near_hash_threshold"],
    )
    # Quarantine both sides of uncertain within-cohort matches. Historical images are screened as a superset.
    suspect = {hit["sample_id"] for hit in hits} | {hit["other"] for hit in hits if hit["scope"] == "cohort"}
    accepted = []
    for row, signature in zip(rows, signatures, strict=True):
        sha, pixels, (phash, dhash) = signature
        record = {
            **row, "annotation_kind": "manual", "sha256": sha, "pixel_sha256": pixels,
            "phash": f"{phash:016x}", "dhash": f"{dhash:016x}",
        }
        if row["sample_id"] in suspect:
            exclusions.append({**record, "reason": "exact_or_perceptual_match_quarantine"})
        else:
            accepted.append(record)
    if len({item["pixel_sha256"] for item in accepted}) != len(accepted):
        raise ValueError("Exact pixel duplicates remain after quarantine")
    if input_hash != file_digest(workbook):
        raise ValueError("Workbook changed during data intake")
    subsets = assign_split(accepted, config["split"])
    development = {key: subsets[key] for key in ("train", "dev")}
    audit = {
        "status": "cohort_frozen", "workbook_sha256": input_hash, "sources": sources,
        "mirrored_files_excluded": len(mirrored), "historical_images_screened": historical_count,
        "class_counts": {key: dict(Counter(row["constitution_raw"] for row in values)) for key, values in subsets.items()},
        "counts": {key: len(values) for key, values in subsets.items()},
        "exclusion_counts": dict(Counter(row["reason"] for row in exclusions)),
        "historical_development_registry_available": source_path(root, config["historical_development_registry"]).is_file(),
        "historical_protected_registry_available": source_path(root, config["historical_protected_registry"]).is_file(),
        "reference_label_origin": config["reference_label_origin"],
        "reference_label_independence": config["reference_label_independence"],
        "rule_origin_independence": config["rule_origin_independence"],
        "external_chain_verified": False,
        "test_label": "constitution_stage_holdout",
    }
    payloads = {
        "development.json": development, "sealed_test.json": subsets["test"],
        "rules.json": rules, "exclusions.json": exclusions, "overlap_candidates.json": hits,
    }
    if (output / "intake.json").is_file():
        saved = read_json(output / "intake.json")
        if any(read_json(output / name) != content for name, content in payloads.items()):
            raise ValueError("The frozen cohort differs. Use a new output directory for a changed cohort.")
        if any(saved[key] != value for key, value in audit.items()):
            raise ValueError("The frozen cohort provenance differs")
        for name, expected in saved["hashes"].items():
            if file_digest(output / name) != expected:
                raise ValueError(f"Frozen cohort artifact changed: {name}")
        return saved
    for name, content in payloads.items():
        write_json(output / name, content)
    manifest = output / "constitution_manifest.csv"
    write_manifest_csv(manifest, subsets, config["phenotypes"])
    audit["hashes"] = {name: file_digest(output / name) for name in (*payloads, manifest.name)}
    write_json(output / "intake.json", audit)
    return audit
