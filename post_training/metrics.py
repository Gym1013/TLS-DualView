"""Classification metric helpers for post-training evaluation."""

from __future__ import annotations

from typing import Dict, List, Sequence

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def compute_classification_metrics(
    labels: Sequence[int],
    predictions: Sequence[int],
    losses: Sequence[tuple[float, int]],
    label_names: Dict[int, str],
) -> dict:
    num_labels = max(label_names.keys(), default=-1) + 1
    label_ids = list(range(num_labels))
    total = len(labels)
    weighted_loss_sum = sum(loss * count for loss, count in losses)
    weighted_loss_count = sum(count for _loss, count in losses)

    if num_labels <= 0:
        return {
            "loss": weighted_loss_sum / max(1, weighted_loss_count),
            "accuracy": 0.0,
            "total": total,
            "correct": 0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "balanced_accuracy": 0.0,
            "weighted_precision": 0.0,
            "weighted_recall": 0.0,
            "weighted_f1": 0.0,
            "confusion_matrix": [],
            "per_class": [],
        }

    confusion = confusion_matrix(labels, predictions, labels=label_ids).tolist()
    correct = sum(confusion[index][index] for index in label_ids)
    accuracy = correct / max(1, total)

    per_precision, per_recall, per_f1, per_support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=label_ids,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=label_ids,
        average="macro",
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=label_ids,
        average="weighted",
        zero_division=0,
    )
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=label_ids,
        average="micro",
        zero_division=0,
    )

    per_class: List[dict] = []
    for index in label_ids:
        support = int(per_support[index])
        predicted = sum(row[index] for row in confusion)
        correct_for_class = confusion[index][index]
        per_class.append(
            {
                "label_id": index,
                "label_name": label_names.get(index, str(index)),
                "support": support,
                "predicted": predicted,
                "correct": correct_for_class,
                "accuracy": correct_for_class / support if support else 0.0,
                "precision": float(per_precision[index]),
                "recall": float(per_recall[index]),
                "f1": float(per_f1[index]),
            }
        )

    return {
        "loss": weighted_loss_sum / max(1, weighted_loss_count),
        "accuracy": accuracy,
        "total": total,
        "correct": correct,
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "balanced_accuracy": float(macro_recall),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "confusion_matrix": confusion,
        "per_class": per_class,
    }
