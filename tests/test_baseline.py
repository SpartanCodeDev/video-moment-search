"""Tests for vms/baseline.py (PLAN §7)."""
import numpy as np

from vms.baseline import baseline_search
from vms.events import grid_times

STEP = 0.25


def test_baseline_runs():
    grid = grid_times(2.0, STEP)                         # 9 points: 0 .. 2.0
    ns = np.array([1.0, 0.8, 0.0, 0.0, 0.0, 0.6, 0.6, 0.6, 0.0])
    na = np.array([0.4, 0.4, 0.0, 0.0, 1.0, 0.6, 0.2, 0.6, 0.0])
    # averages: .7 .6 0 0 .5 .6 .4 .6 0 -> runs at threshold .5: [0,1], [4,5], [7]
    r = baseline_search(ns, na, grid, 0.5, STEP, 2.0, "gunshot", "door_closing")
    assert [x.sound.event_id for x in r] == ["joint-000", "joint-001", "joint-002"]
    assert [(x.sound.start, x.sound.end) for x in r] == [(0.0, 0.375), (0.875, 1.375), (1.625, 1.875)]
    assert [x.sound.score for x in r] == [0.7, 0.6, 0.6]
    first = r[0]
    assert first.sound.label == "gunshot" and first.action.label == "door_closing"
    assert first.action.event_id == "joint-000"
    assert (first.action.start, first.action.end, first.action.score) == (0.0, 0.375, 0.7)
    assert first.overlap == 0.375


def test_baseline_nothing():
    grid = grid_times(1.0, STEP)
    assert baseline_search(np.zeros(5), np.ones(5) * 0.9, grid, 0.5, STEP, 1.0, "gunshot", "door_closing") == []
