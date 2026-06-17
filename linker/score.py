"""Linker P/R/F1 scoring."""

from collections import defaultdict
from linker.types import LinkResult, GoldSpan


def _get(obj, *names):
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]

        if hasattr(obj, name):
            return getattr(obj, name)

    return None


def _span_key(obj):
    return (
        _get(obj, "doc_id"),
        _get(obj, "start"),
        _get(obj, "end"),
    )


def _doc_id(obj):
    return _get(obj, "doc_id")


def _pred_tuple(pred):
    return (
        _get(pred, "predicted_node_id", "node_id"),
        _get(pred, "predicted_type_label", "type_label"),
    )


def _gold_tuple(gold):
    return (
        _get(gold, "gold_node_id", "node_id", "predicted_node_id"),
        _get(gold, "gold_type_label", "type_label", "predicted_type_label"),
    )


def score(predictions: list[LinkResult], gold: list[GoldSpan]) -> dict:
    """Compute precision, recall, F1 over (node_id, type_label) tuples."""

    gold_by_doc = defaultdict(list)

    for item in gold:
        gold_by_doc[_doc_id(item)].append(item)

    # This automatically filters predictions to the gold span set,
    # because we only look up predictions using gold span keys.
    pred_by_span = {
        _span_key(pred): pred
        for pred in predictions
    }

    per_doc_precision = []
    per_doc_recall = []
    per_doc_f1 = []

    for doc_id, gold_items in gold_by_doc.items():
        if not gold_items:
            continue

        tp = 0
        fp = 0
        fn = 0

        for gold_item in gold_items:
            key = _span_key(gold_item)
            pred_item = pred_by_span.get(key)

            gold_node_id, gold_type_label = _gold_tuple(gold_item)

            if pred_item is None:
                pred_node_id, pred_type_label = None, None
            else:
                pred_node_id, pred_type_label = _pred_tuple(pred_item)

            gold_is_nil = gold_node_id is None
            pred_is_nil = pred_node_id is None

            if not gold_is_nil and not pred_is_nil:
                if (pred_node_id, pred_type_label) == (gold_node_id, gold_type_label):
                    tp += 1
                else:
                    fp += 1
                    fn += 1

            elif not gold_is_nil and pred_is_nil:
                fn += 1

            elif gold_is_nil and not pred_is_nil:
                fp += 1

            else:
                # NIL prediction on NIL gold = true negative.
                # It is not counted in precision or recall.
                pass

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        per_doc_precision.append(precision)
        per_doc_recall.append(recall)
        per_doc_f1.append(f1)

    if not per_doc_precision:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    return {
        "precision": sum(per_doc_precision) / len(per_doc_precision),
        "recall": sum(per_doc_recall) / len(per_doc_recall),
        "f1": sum(per_doc_f1) / len(per_doc_f1),
    }