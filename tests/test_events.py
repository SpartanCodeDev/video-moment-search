"""Tests for vms/events.py (PLAN §3, §4.2, §4.3)."""
import numpy as np
import pytest

from vms.events import grid_times, normalize, scores_to_events

STEP = 0.25


def test_grid_times():
    assert grid_times(1.0, STEP).tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert len(grid_times(30.0, STEP)) == 121
    assert len(grid_times(1.1, STEP)) == 5


def _events(scores, duration, threshold=0.5):
    grid = grid_times(duration, STEP)
    return scores_to_events(np.array(scores, float), grid, threshold, "x", STEP, duration)


def test_single_middle_bin():
    ev = _events([0, 0, 0.9, 0, 0], 1.0)
    assert len(ev) == 1
    assert (ev[0].start, ev[0].end, ev[0].score, ev[0].event_id) == (0.375, 0.625, 0.9, "x-000")


def test_first_bin_clipped_to_zero():
    ev = _events([0.8, 0, 0, 0, 0], 1.0)
    assert (ev[0].start, ev[0].end) == (0.0, 0.125)


def test_last_bin_clipped_to_duration():
    ev = _events([0, 0, 0, 0, 0.8], 1.0)
    assert (ev[0].start, ev[0].end) == (0.875, 1.0)
    ev = _events([0, 0, 0, 0, 0.8], 1.1)  # last grid point 1.0, bin [0.875, 1.125] -> clip at 1.1
    assert ev[0].end == pytest.approx(1.1)


def test_threshold_is_inclusive():
    assert len(_events([0, 0.5, 0, 0, 0], 1.0)) == 1
    assert _events([0, 0.4999, 0, 0, 0], 1.0) == []


def test_two_runs_numbered_in_time_order():
    ev = _events([0.9, 0.7, 0, 0.6, 0.8], 1.0)
    assert [e.event_id for e in ev] == ["x-000", "x-001"]
    assert (ev[0].start, ev[0].end, ev[0].score) == (0.0, 0.375, 0.9)
    assert (ev[1].start, ev[1].end, ev[1].score) == (0.625, 1.0, 0.8)


def test_nothing_active():
    assert _events([0.1] * 5, 1.0) == []


def test_normalize():
    assert normalize([0.0, 0.25, 0.5, 1.0], 0.25, 0.75).tolist() == [0.0, 0.0, 0.5, 1.0]
    with pytest.raises(ValueError):
        normalize([0.1], 0.5, 0.5)
    with pytest.raises(ValueError):
        normalize([0.1], 0.6, 0.5)
