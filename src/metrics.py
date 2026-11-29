"""Evaluation: macro-averaged F_0.5 per Source-1 entity (singletons included).

F_0.5 = (1.25 * P * R) / (0.25 * P + R)
Per-entity conventions (matching the README):
- true empty & pred empty -> 1.0   (correct singleton)
- true empty & pred non-empty -> 0.0
- true non-empty & pred empty -> 0.0
- both non-empty -> standard formula
"""


def f_beta(precision: float, recall: float, beta: float = 0.5) -> float:
    b2 = beta * beta
    denom = b2 * precision + recall
    if denom == 0:
        return 0.0
    return (1 + b2) * precision * recall / denom


def entity_score(pred: set, truth: set) -> float:
    if not truth and not pred:
        return 1.0
    if not truth or not pred:
        return 0.0
    tp = len(pred & truth)
    precision = tp / len(pred)
    recall = tp / len(truth)
    return f_beta(precision, recall, 0.5)


def macro_f05(predictions: dict, truth: dict) -> dict:
    """predictions/truth: s1_id -> set(matched ids). Truth keys define the eval set."""
    total = 0.0
    n = 0
    for s1, tset in truth.items():
        pset = predictions.get(s1, set())
        total += entity_score(set(pset), set(tset))
        n += 1
    macro = total / n if n else 0.0
    return {"macro_f05": macro, "n_entities": n}


def micro_stats(predictions: dict, truth: dict) -> dict:
    tp = fp = fn = 0
    for s1, tset in truth.items():
        pset = set(predictions.get(s1, set()))
        tset = set(tset)
        tp += len(pset & tset)
        fp += len(pset - tset)
        fn += len(tset - pset)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "micro_precision": precision, "micro_recall": recall,
        "micro_f05": f_beta(precision, recall, 0.5),
    }
