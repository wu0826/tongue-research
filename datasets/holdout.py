"""Image-group-aware fixed holdouts; labels are used only for stratification."""
from collections import defaultdict

import numpy as np


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left, right):
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[max(left, right)] = min(left, right)


def perceptual_hashes(image):
    import cv2
    gray = np.asarray(image.convert('L').resize((32, 32)), dtype=np.float32)
    block = cv2.dct(gray)[:8, :8].reshape(-1)
    bits = block > np.median(block[1:])
    bits[0] = False
    small = np.asarray(image.convert('L').resize((9, 8)), dtype=np.int16)
    difference = (small[:, 1:] > small[:, :-1]).reshape(-1)
    encode = lambda values: int.from_bytes(np.packbits(values).tobytes(), 'big')
    return encode(bits), encode(difference)


def near_pairs(hashes, second=None, threshold=6):
    """Require both pHash and dHash Hamming distance to be small."""
    lookup = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)
    right = np.asarray(hashes if second is None else second, dtype=np.uint64)
    for index, pair in enumerate(hashes):
        start = index + 1 if second is None else 0
        if start >= len(right):
            continue
        xor = np.bitwise_xor(right[start:], np.asarray(pair, dtype=np.uint64))
        distance = lookup[xor.view(np.uint8).reshape(-1, 2, 8)].sum(axis=2)
        matches = np.flatnonzero((distance <= threshold).all(axis=1))
        for match in matches:
            yield index, int(start + match), int(distance[match, 0]), int(distance[match, 1])


def grouped_three_way_split(group_ids, labels, known, test_count, val_count, test_known, val_known, seed=42):
    """Stratify groups, then move singleton groups to meet exact image counts."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    groups = defaultdict(list)
    for index, group in enumerate(group_ids):
        groups[group].append(index)
    identifiers = sorted(groups)
    labels = np.asarray(labels, dtype=int)
    known = np.asarray(known, dtype=bool)
    grouped = np.array([labels[groups[group]].sum(0) for group in identifiers])
    grouped_known = np.array([int(known[groups[group]].sum()) for group in identifiers])
    sizes = np.array([len(groups[group]) for group in identifiers])
    rng = np.random.RandomState(seed)

    def select(indices, wanted, wanted_known, split_seed):
        indices = np.array(sorted(indices), dtype=int)
        indicators = np.column_stack((grouped[indices] > 0, grouped_known[indices] > 0,
                                      grouped_known[indices] < sizes[indices]))
        splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=wanted / int(sizes[indices].sum()), random_state=split_seed)
        first, second = next(splitter.split(np.zeros((len(indices), 1)), indicators))
        development, selected = set(indices[first].tolist()), set(indices[second].tolist())
        target = grouped[indices].sum(0) * wanted / sizes[indices].sum()
        denominator = np.maximum(grouped[indices].sum(0), 1)
        for observed, desired in ((True, wanted_known), (False, wanted - wanted_known)):
            def current():
                return int(sum((grouped_known[i] if observed else sizes[i] - grouped_known[i]) for i in selected))
            while current() != desired:
                adding = current() < desired
                origin, destination = (development, selected) if adding else (selected, development)
                candidates = [i for i in sorted(origin) if sizes[i] == 1 and bool(grouped_known[i]) == observed]
                candidates = rng.permutation(candidates)
                if not len(candidates):
                    raise ValueError('Exact holdout counts require singleton groups; do not split a protected group')
                total = grouped[sorted(selected)].sum(0)
                projected = total + (1 if adding else -1) * grouped[candidates]
                score = (((projected - target) / denominator) ** 2).sum(1)
                remaining = grouped[sorted(origin)].sum(0) - grouped[candidates]
                score[(remaining < 1).any(axis=1)] = np.inf
                if not np.isfinite(score).any():
                    raise ValueError('Cannot balance holdout without losing a class in the origin split')
                chosen = int(candidates[score.argmin()])
                origin.remove(chosen)
                destination.add(chosen)
        return development, selected

    remaining, test = select(range(len(identifiers)), test_count, test_known, seed)
    train, val = select(remaining, val_count, val_known, seed + 1)
    assignment = {}
    for name, selected in [('train', train), ('val', val), ('test', test)]:
        for group_index in selected:
            for row_index in groups[identifiers[group_index]]:
                assignment[row_index] = name
    if len(assignment) != len(group_ids):
        raise AssertionError('Some images were omitted from the split')
    return [assignment[index] for index in range(len(group_ids))]
