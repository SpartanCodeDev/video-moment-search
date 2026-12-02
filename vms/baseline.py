"""Average-score baseline (PLAN §7): average the sound and action scores per grid point."""

from __future__ import annotations

import numpy as np

from vms.events import scores_to_events
from vms.types import Event, MatchResult


def baseline_search(norm_sound, norm_action, grid, threshold: float, step: float,
                    duration: float, sound_label: str, action_label: str) -> list[MatchResult]:
    """Runs where (n_S + n_A) / 2 >= threshold become results (no refinement here).

    Each run gives one result whose sound and action share the same interval,
    with ids joint-000, joint-001, ... and overlap = run length.
    """
    avg = (np.asarray(norm_sound, dtype=np.float64) + np.asarray(norm_action, dtype=np.float64)) / 2
    joint = scores_to_events(avg, grid, threshold, "joint", step, duration)
    results = []
    for ev in joint:
        sound = Event(ev.event_id, sound_label, ev.start, ev.end, ev.score)
        action = Event(ev.event_id, action_label, ev.start, ev.end, ev.score)
        results.append(MatchResult(sound=sound, action=action, overlap=ev.end - ev.start))
    return results
