"""Turn per-grid-point scores into events (PLAN §3, §4.2, §4.3)."""

from __future__ import annotations

import math

import numpy as np

from vms.types import Event


def grid_times(duration: float, step: float) -> np.ndarray:
    """Grid points t_k = k * step for k = 0 .. K-1, K = floor(duration/step + 1e-9) + 1.

    The 1e-9 stops float noise (e.g. 29.999999/0.25) from dropping the last point.
    """
    k = math.floor(duration / step + 1e-9) + 1
    return np.arange(k, dtype=np.float64) * step


def normalize(scores, lo: float, hi: float) -> np.ndarray:
    """Map raw scores to [0, 1]: (s - lo) / (hi - lo), clipped."""
    if hi <= lo:
        raise ValueError(f"normalize needs hi > lo (got lo={lo}, hi={hi})")
    s = np.asarray(scores, dtype=np.float64)
    return np.clip((s - lo) / (hi - lo), 0.0, 1.0)


def active_runs(active) -> list[tuple[int, int]]:
    """(first, last) index pairs (inclusive) of consecutive True values."""
    runs, first = [], None
    for k, on in enumerate(active):
        if on and first is None:
            first = k
        elif not on and first is not None:
            runs.append((first, k - 1))
            first = None
    if first is not None:
        runs.append((first, len(active) - 1))
    return runs


def scores_to_events(norm_scores, grid, threshold: float, label: str, step: float,
                     duration: float) -> list[Event]:
    """Each maximal run of bins with score >= threshold becomes one event.

    A bin is [t_k - step/2, t_k + step/2] clipped to [0, duration]. The event
    score is the highest normalized score inside the run. Ids are label-000,
    label-001, ... in time order.
    """
    scores = np.asarray(norm_scores, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    events = []
    for first, last in active_runs(scores >= threshold):
        start = max(0.0, float(grid[first]) - step / 2)
        end = min(float(duration), float(grid[last]) + step / 2)
        if end <= start:
            continue
        events.append(Event(event_id=f"{label}-{len(events):03d}", label=label,
                            start=start, end=end, score=float(scores[first:last + 1].max())))
    return events
