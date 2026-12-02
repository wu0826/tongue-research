"""Evaluation and paired comparisons on the same ordered constitution samples."""

import numpy as np

from .probability_metrics import probability_metrics
from .tonguexpert_ensemble import fuse


VARIANTS = {
    "frozen_A": ("frozen", False),
    "frozen_B": ("frozen", True),
    "partial_B": ("partial", True),
}


def summarize_members(predictions, rows, classes, members):
    targets = [row["target"] for row in rows]
    sample_ids = [row["sample_id"] for row in rows]
    if len(set(sample_ids)) != len(sample_ids) or set(predictions) != set(members):
        raise ValueError("Wrong prediction IDs or ensemble members")
    result = {member: np.asarray(predictions[member], dtype=np.float64) for member in members}
    stacked = np.stack([result[member] for member in members], axis=1)
    result["ensemble"] = fuse({"constitution": stacked}, np.full(len(members), 1 / len(members)))["constitution"]
    return {
        key: {"metrics": probability_metrics(targets, values, classes), "probabilities": values.tolist()}
        for key, values in result.items()
    }


def _bootstrap_macro_f1(target, predicted, draws, class_count):
    flat = target * class_count + predicted
    one_hot = np.eye(class_count ** 2, dtype=np.int8)[flat]
    counts = one_hot[draws].sum(axis=1).reshape(len(draws), class_count, class_count)
    true_positive = counts.diagonal(axis1=1, axis2=2)
    denominator = counts.sum(axis=1) + counts.sum(axis=2)
    return np.divide(2 * true_positive, denominator, out=np.zeros_like(denominator, dtype=float),
                     where=denominator > 0).mean(axis=1)


def paired_delta(candidate, reference, rows, classes, parameters):
    target = np.array([row["target"] for row in rows])
    rng = np.random.default_rng(parameters["seed"])
    groups = [np.flatnonzero(target == index) for index in range(len(classes))]
    if any(len(group) == 0 for group in groups):
        raise ValueError("Every constitution class needs support in the paired comparison")
    # Stratified draws retain the observed support of every class and the image-level pairing.
    draws = np.concatenate([
        rng.choice(group, size=(parameters["replicates"], len(group)), replace=True) for group in groups
    ], axis=1)
    left = np.asarray(candidate["probabilities"]).argmax(axis=1)
    right = np.asarray(reference["probabilities"]).argmax(axis=1)
    deltas = _bootstrap_macro_f1(target, left, draws, len(classes)) - _bootstrap_macro_f1(target, right, draws, len(classes))
    return {
        "macro_f1_delta": candidate["metrics"]["macro_f1"] - reference["metrics"]["macro_f1"],
        "ci95": np.quantile(deltas, [0.025, 0.975]).tolist(), "replicates": parameters["replicates"],
        "paired_samples": len(target), "bootstrap": "paired_stratified_by_reference_class",
    }
