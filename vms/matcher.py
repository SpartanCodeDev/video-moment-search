"""Overlap matcher, the main method (PLAN §6).

A sound is kept only if it overlaps (for a positive length of time) with an
action event. Touching intervals (one ends exactly where the other starts) do
not count.
"""

from __future__ import annotations

from vms.types import Event, MatchResult


def overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Length of the shared part of two intervals; <= 0 means they do not overlap."""
    return min(a_end, b_end) - max(a_start, b_start)


def match_events(sound_events: list[Event], action_events: list[Event]) -> list[MatchResult]:
    """One result per sound event that overlaps at least one action event.

    The attached action is the one with the greatest overlap; ties go to the
    earlier action start, then the smaller event_id. Results are in time order
    of the sounds (start, then event_id).
    """
    results = []
    for s in sorted(sound_events, key=lambda e: (e.start, e.event_id)):
        candidates = [(overlap(s.start, s.end, v.start, v.end), v) for v in action_events]
        candidates = [(ov, v) for ov, v in candidates if ov > 0]
        if not candidates:
            continue
        best_ov, best = min(candidates, key=lambda c: (-c[0], c[1].start, c[1].event_id))
        results.append(MatchResult(sound=s, action=best, overlap=float(best_ov)))
    return results
