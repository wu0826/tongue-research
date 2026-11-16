"""Categorical probability metrics; AUC uses probabilities and average ranks for ties."""
import numpy as np
from .classification_metrics import summarize_classification_metrics


def binary_auc(targets, scores):
    targets, scores = np.asarray(targets, dtype=bool), np.asarray(scores, dtype=float)
    positive, negative = int(targets.sum()), int((~targets).sum())
    if not positive or not negative:
        return None
    order = np.argsort(scores, kind='mergesort')
    sorted_scores = scores[order]
    boundaries = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(scores)]
    ranks = np.empty(len(scores), dtype=float)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[start:end]] = (start + end + 1) / 2
    return float((ranks[targets].sum() - positive * (positive + 1) / 2) / (positive * negative))


def probability_metrics(targets, probabilities, class_names):
    target = np.asarray(targets, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=float)
    count = len(class_names)
    if probabilities.shape != (len(target), count) or len(target) == 0:
        raise ValueError('Expected nonempty N x C probabilities matching targets')
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid class probabilities')
    if (target < 0).any() or (target >= count).any():
        raise ValueError('Target outside class range')
    metrics = summarize_classification_metrics(probabilities.argmax(1).tolist(), target.tolist(), class_names, count)
    aucs = [binary_auc(target == index, probabilities[:, index]) for index in range(count)]
    metrics.update(auc=float(np.mean(aucs)) if all(value is not None for value in aucs) else None,
                   auc_per_class=aucs, auc_definition='macro_one_vs_rest',
                   auc_undefined_classes=[class_names[index] for index, value in enumerate(aucs) if value is None])
    return metrics
