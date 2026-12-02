"""Evaluation metrics with the exact definitions of PLAN §10."""

from __future__ import annotations

from dataclasses import dataclass

NAN = float("nan")


@dataclass
class QueryOutcome:
    """What one evaluation query returned and what it should have returned."""
    query_id: str
    qtype: str                                   # positive | wrong_time | absent_sound | absent_action
    predicted: list[tuple[float, float]]         # predicted sound intervals (in result order)
    expected: list[tuple[float, float]]          # GT sound intervals (empty for negatives)
    sound_detected: bool | None = None           # wrong_time only
    action_detected: bool | None = None          # wrong_time only


def _ratio(num: float, den: float) -> float:
    """num / den, or nan when den is 0."""
    return num / den if den else NAN


def _f1(precision: float, recall: float) -> float:
    """Harmonic mean; nan if either is nan, 0.0 if both are 0."""
    if precision != precision or recall != recall:  # nan check
        return NAN
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def tiou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Temporal intersection-over-union of two intervals (0 if they only touch)."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def pair_one_to_one(preds, gts, thr: float = 0.5) -> list[tuple[int, int, float]]:
    """Greedy one-to-one pairing of predictions with GT intervals.

    All pairs with tIoU >= thr, best tIoU first (ties: earlier prediction start,
    then earlier GT start). Each prediction and each GT is used at most once.
    Returns (prediction index, GT index, tIoU) in the order they were picked.
    """
    pairs = [(i, j, tiou(p, g)) for i, p in enumerate(preds) for j, g in enumerate(gts)]
    pairs = [x for x in pairs if x[2] >= thr]
    pairs.sort(key=lambda x: (-x[2], preds[x[0]][0], gts[x[1]][0]))
    used_p, used_g, picked = set(), set(), []
    for i, j, t in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            picked.append((i, j, t))
    return picked


def compute_query_metrics(outcomes: list[QueryOutcome], thr: float = 0.5) -> dict:
    """Retrieval metrics over a set of queries (PLAN §10)."""
    positives = [o for o in outcomes if o.qtype == "positive"]
    negatives = [o for o in outcomes if o.qtype != "positive"]
    by_type = {t: [o for o in negatives if o.qtype == t]
               for t in ("wrong_time", "absent_sound", "absent_action")}

    matched = {o.query_id: len(pair_one_to_one(o.predicted, o.expected, thr)) for o in outcomes}
    n_matched = sum(matched.values())
    n_predictions = sum(len(o.predicted) for o in outcomes)
    n_gt = sum(len(o.expected) for o in positives)

    def fmr(group):  # share of negative queries that returned anything
        return _ratio(sum(1 for o in group if o.predicted), len(group))

    credited = sum(1 for o in by_type["wrong_time"]
                   if not o.predicted and o.sound_detected is True and o.action_detected is True)
    precision = _ratio(n_matched, n_predictions)
    recall = _ratio(n_matched, n_gt)
    return {
        "positive_retrieval": _ratio(sum(1 for o in positives if matched[o.query_id] >= 1),
                                     len(positives)),
        "false_match_rate": fmr(negatives),
        "fmr_wrong_time": fmr(by_type["wrong_time"]),
        "fmr_absent_sound": fmr(by_type["absent_sound"]),
        "fmr_absent_action": fmr(by_type["absent_action"]),
        "instance_precision": precision,
        "instance_recall": recall,
        "instance_f1": _f1(precision, recall),
        "credited_empty_wrong_time": _ratio(credited, len(by_type["wrong_time"])),
        "credited_empty_count": credited,
        "n_positive": len(positives),
        "n_negative": len(negatives),
        "n_wrong_time": len(by_type["wrong_time"]),
        "n_absent_sound": len(by_type["absent_sound"]),
        "n_absent_action": len(by_type["absent_action"]),
        "n_predictions": n_predictions,
        "n_gt": n_gt,
    }


def event_detection_metrics(pred: list[tuple[float, float]], gt: list[tuple[float, float]],
                            thr: float = 0.5) -> dict:
    """Precision / recall / F1 of detected events vs GT intervals (one-to-one, tIoU >= thr)."""
    n_matched = len(pair_one_to_one(pred, gt, thr))
    precision = _ratio(n_matched, len(pred))
    recall = _ratio(n_matched, len(gt))
    return {"precision": precision, "recall": recall, "f1": _f1(precision, recall),
            "n_pred": len(pred), "n_gt": len(gt), "n_matched": n_matched}
