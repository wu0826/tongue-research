"""Detection-label integrity checks; unlisted classes never become clinical negatives."""
from collections import Counter
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def valid_bbox(box, width, height, tolerance=2.):
    if len(box) != 4 or not all(math.isfinite(float(value)) for value in box):
        return False
    x, y, box_width, box_height = map(float, box)
    return (box_width > 0 and box_height > 0 and x >= -tolerance and y >= -tolerance and
            x + box_width <= width + tolerance and y + box_height <= height + tolerance)


def read_yolo(path, width, height):
    objects = []
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError('Expected YOLO detection rows with class, center x/y, width/height')
        category = int(values[0])
        cx, cy, bw, bh = map(float, values[1:])
        objects.append((category, [(cx - bw / 2) * width, (cy - bh / 2) * height, bw * width, bh * height]))
    return objects


def read_voc(path, include_size=False):
    root = ET.parse(path).getroot()
    objects = []
    for item in root.findall('object'):
        box = item.find('bndbox')
        left, top, right, bottom = [float(box.findtext(key)) for key in ('xmin', 'ymin', 'xmax', 'ymax')]
        objects.append((int(item.findtext('name')), [left, top, right - left, bottom - top]))
    if include_size:
        return root.findtext('filename'), objects, (int(root.findtext('size/width')), int(root.findtext('size/height')))
    return root.findtext('filename'), objects


def compare_objects(left, right, tolerance=2.):
    if Counter(item[0] for item in left) != Counter(item[0] for item in right):
        return False
    unmatched = list(right)
    for category, box in left:
        choices = [(max(abs(float(a) - float(b)) for a, b in zip(box, candidate)), index)
                   for index, (label, candidate) in enumerate(unmatched) if label == category]
        distance, index = min(choices)
        if distance > tolerance:
            return False
        unmatched.pop(index)
    return True


def positive_class_names(objects, categories, safe_ids=None):
    values = set(int(item[0]) for item in objects)
    if safe_ids is not None:
        values &= set(safe_ids)
    return sorted(categories[index] for index in values)


def select_groups_exact(rows, count, seed=42):
    """Multilabel group selection, preserving groups and exact image count."""
    import json
    from collections import defaultdict
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    if len(rows) < count:
        raise ValueError('Insufficient eligible images after leakage and annotation checks')
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['group_id']].append(index)
    identifiers = sorted(groups)
    names = sorted({name for row in rows for name in json.loads(row['consensus_positive_names'])})
    vectors = np.array([[sum(name in json.loads(rows[index]['consensus_positive_names']) for index in groups[group])
                         for name in names] for group in identifiers], dtype=int)
    sizes = np.array([len(groups[group]) for group in identifiers])
    if count == len(rows):
        return list(rows)
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=count / len(rows), random_state=seed)
    unused, chosen = next(splitter.split(np.zeros((len(identifiers), 1)), vectors > 0))
    chosen, unused = set(chosen.tolist()), set(unused.tolist())
    target, denominator = vectors.sum(0) * count / len(rows), np.maximum(vectors.sum(0), 1)
    rng = np.random.RandomState(seed)
    while int(sum(sizes[index] for index in chosen)) != count:
        adding = int(sum(sizes[index] for index in chosen)) < count
        origin, destination = (unused, chosen) if adding else (chosen, unused)
        candidates = rng.permutation([index for index in sorted(origin) if sizes[index] == 1])
        if not len(candidates):
            raise ValueError('Cannot obtain exact size without splitting a protected image group')
        total = vectors[sorted(chosen)].sum(0)
        projected = total + (1 if adding else -1) * vectors[candidates]
        scores = (((projected - target) / denominator) ** 2).sum(1)
        selected = int(candidates[scores.argmin()])
        origin.remove(selected)
        destination.add(selected)
    return [rows[index] for group_index in sorted(chosen) for index in groups[identifiers[group_index]]]
