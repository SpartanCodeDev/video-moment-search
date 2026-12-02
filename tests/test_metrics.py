"""Tests for vms/metrics.py (PLAN §10)."""
import math

import pytest

from vms.metrics import (QueryOutcome, compute_query_metrics, event_detection_metrics,
                         pair_one_to_one, tiou)


def test_tiou():
    assert tiou((1, 2), (1, 2)) == 1.0
    assert tiou((0, 1), (2, 3)) == 0.0
    assert tiou((0, 1), (1, 2)) == 0.0
    assert tiou((0, 2), (1, 3)) == pytest.approx(1 / 3)
    assert tiou((0, 2), (0, 1)) == pytest.approx(0.5)
    assert tiou((1, 1), (1, 1)) == 0.0


def test_one_to_one():
    pairs = pair_one_to_one([(0.0, 1.0), (0.1, 1.0)], [(0.0, 1.0)])
    assert pairs == [(0, 0, 1.0)]
    # Equal tIoU -> earlier prediction start wins.
    pairs = pair_one_to_one([(0.2, 1.2), (-0.2, 0.8)], [(0.0, 1.0)])
    assert len(pairs) == 1 and pairs[0][0] == 1
    # Below threshold -> no pair.
    assert pair_one_to_one([(0.0, 1.0)], [(0.8, 2.0)]) == []


def _outcomes():
    return [
        QueryOutcome("p1", "positive", [(1, 2), (5, 6)], [(1, 2)]),          # 1 match, 1 extra
        QueryOutcome("p2", "positive", [], [(10, 11)]),                      # missed
        QueryOutcome("w1", "wrong_time", [], [], True, True),                # credited empty
        QueryOutcome("w2", "wrong_time", [(3, 4)], [], True, True),          # false match
        QueryOutcome("s1", "absent_sound", [], []),
        QueryOutcome("a1", "absent_action", [(7, 8)], []),                   # false match
    ]


def test_compute_query_metrics_by_hand():
    m = compute_query_metrics(_outcomes())
    assert m["positive_retrieval"] == 0.5
    assert m["false_match_rate"] == 0.5          # w2, a1 out of 4 negatives
    assert m["fmr_wrong_time"] == 0.5
    assert m["fmr_absent_sound"] == 0.0
    assert m["fmr_absent_action"] == 1.0
    assert m["instance_precision"] == 0.25       # 1 matched / 4 predictions
    assert m["instance_recall"] == 0.5           # 1 matched / 2 GT
    assert m["instance_f1"] == pytest.approx(1 / 3)
    assert m["credited_empty_count"] == 1
    assert m["credited_empty_wrong_time"] == 0.5
    assert (m["n_positive"], m["n_negative"], m["n_wrong_time"], m["n_absent_sound"],
            m["n_absent_action"], m["n_predictions"], m["n_gt"]) == (2, 4, 2, 1, 1, 4, 2)


def test_credited_empty_needs_both_flags():
    outs = [QueryOutcome("w1", "wrong_time", [], [], True, False),
            QueryOutcome("w2", "wrong_time", [], [], False, True),
            QueryOutcome("w3", "wrong_time", [], [], None, None)]
    m = compute_query_metrics(outs)
    assert m["credited_empty_count"] == 0 and m["credited_empty_wrong_time"] == 0.0


def test_zero_denominators_are_nan():
    m = compute_query_metrics([QueryOutcome("s1", "absent_sound", [], [])])
    for key in ("positive_retrieval", "fmr_wrong_time", "fmr_absent_action", "instance_precision",
                "instance_recall", "instance_f1", "credited_empty_wrong_time"):
        assert math.isnan(m[key]), key
    assert m["false_match_rate"] == 0.0


def test_event_detection_metrics():
    d = event_detection_metrics([(0, 1), (5, 6), (9, 10)], [(0, 1), (5.1, 6.1)])
    assert (d["n_pred"], d["n_gt"], d["n_matched"]) == (3, 2, 2)
    assert d["precision"] == pytest.approx(2 / 3) and d["recall"] == 1.0
    assert d["f1"] == pytest.approx(0.8)
    empty = event_detection_metrics([], [])
    assert math.isnan(empty["precision"]) and math.isnan(empty["recall"]) and math.isnan(empty["f1"])
    none_right = event_detection_metrics([(0, 1)], [(5, 6)])
    assert none_right["f1"] == 0.0
