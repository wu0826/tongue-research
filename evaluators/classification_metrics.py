from __future__ import annotations

from typing import Any, Sequence


def summarize_classification_metrics(
    predictions: Sequence[Any] | None = None,
    targets: Sequence[Any] | None = None,
    class_names: Sequence[str] | None = None,
    num_classes: int | None = None,
) -> dict[str, Any]:
    predictions = [int(value) for value in list(predictions or [])]
    targets = [int(value) for value in list(targets or [])]

    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have the same length.")

    if num_classes is None:
        inferred_values = predictions + targets
        num_classes = max(inferred_values) + 1 if inferred_values else 0
    if class_names is None:
        class_names = [str(index) for index in range(num_classes)]
    else:
        class_names = list(class_names)

    confusion_matrix = [
        [0 for _ in range(num_classes)]
        for _ in range(num_classes)
    ]
    for target, prediction in zip(targets, predictions):
        if 0 <= target < num_classes and 0 <= prediction < num_classes:
            confusion_matrix[target][prediction] += 1

    total = len(targets)
    correct = sum(
        1 for target, prediction in zip(targets, predictions)
        if target == prediction
    )
    accuracy = correct / total if total else 0.0

    per_class: list[dict[str, Any]] = []
    precision_values: list[float] = []
    recall_values: list[float] = []
    f1_values: list[float] = []

    for class_index in range(num_classes):
        true_positive = confusion_matrix[class_index][class_index]
        false_positive = sum(
            confusion_matrix[row_index][class_index]
            for row_index in range(num_classes)
            if row_index != class_index
        )
        false_negative = sum(
            confusion_matrix[class_index][column_index]
            for column_index in range(num_classes)
            if column_index != class_index
        )
        support = sum(confusion_matrix[class_index])

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if precision + recall
            else 0.0
        )

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
        per_class.append(
            {
                "class_index": class_index,
                "class_name": class_names[class_index]
                if class_index < len(class_names)
                else str(class_index),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )

    macro_precision = (
        sum(precision_values) / len(precision_values)
        if precision_values
        else 0.0
    )
    macro_recall = (
        sum(recall_values) / len(recall_values)
        if recall_values
        else 0.0
    )
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0

    return {
        "status": "computed",
        "supported_metrics": ["Accuracy", "Precision", "Recall", "Macro-F1"],
        "num_predictions": total,
        "num_targets": total,
        "accuracy": accuracy,
        "precision": macro_precision,
        "recall": macro_recall,
        "macro_f1": macro_f1,
        "confusion_matrix": confusion_matrix,
        "per_class": per_class,
    }
