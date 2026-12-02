"""Tests for vms/matcher.py (PLAN §6)."""
import pytest

from vms.matcher import match_events, overlap
from vms.types import Event


def snd(i, start, end):
    return Event(f"gunshot-{i:03d}", "gunshot", start, end, 0.9)


def act(i, start, end):
    return Event(f"door_closing-{i:03d}", "door_closing", start, end, 0.8)


def test_overlap_value():
    assert overlap(0, 2, 1, 3) == 1
    assert overlap(0, 1, 1, 2) == 0
    assert overlap(0, 1, 2, 3) == -1


def test_overlap_matches():
    r = match_events([snd(0, 24.1, 24.6)], [act(0, 23.8, 25.367)])
    assert len(r) == 1 and r[0].action.event_id == "door_closing-000"
    assert r[0].overlap == pytest.approx(0.5)


def test_touching_does_not_match():
    assert match_events([snd(0, 9.0, 9.5)], [act(0, 8.0, 9.0)]) == []
    assert match_events([snd(0, 7.0, 8.0)], [act(0, 8.0, 9.0)]) == []


def test_sound_inside_action():
    r = match_events([snd(0, 8.2, 8.4)], [act(0, 8.0, 9.0)])
    assert r[0].overlap == pytest.approx(0.2)


def test_bigger_overlap_wins():
    r = match_events([snd(0, 5.0, 6.0)], [act(0, 4.0, 5.2), act(1, 5.5, 7.0)])
    assert r[0].action.event_id == "door_closing-001"


def test_equal_overlap_earlier_start_wins():
    # Both overlap the sound by 0.5 s; act 1 starts earlier.
    r = match_events([snd(0, 5.0, 6.0)], [act(0, 5.5, 7.0), act(1, 4.0, 5.5)])
    assert r[0].action.event_id == "door_closing-001"


def test_equal_overlap_and_start_smaller_id_wins():
    r = match_events([snd(0, 5.0, 6.0)], [act(2, 4.0, 5.5), act(1, 4.0, 5.5)])
    assert r[0].action.event_id == "door_closing-001"


def test_sorted_by_sound_start():
    sounds = [snd(1, 24.0, 24.5), snd(0, 8.0, 8.5)]
    r = match_events(sounds, [act(0, 7.8, 9.4), act(1, 23.8, 25.4)])
    assert [x.sound.event_id for x in r] == ["gunshot-000", "gunshot-001"]
    assert [x.action.event_id for x in r] == ["door_closing-000", "door_closing-001"]


def test_empty_inputs():
    assert match_events([], []) == []
    assert match_events([snd(0, 1, 2)], []) == []
    assert match_events([], [act(0, 1, 2)]) == []


def test_sound_without_action_gives_no_result():
    r = match_events([snd(0, 8.0, 8.5), snd(1, 15.0, 15.5)], [act(0, 7.8, 9.4)])
    assert [x.sound.event_id for x in r] == ["gunshot-000"]


def test_to_dict():
    d = match_events([snd(0, 1.0, 2.0)], [act(0, 1.5, 3.0)])[0].to_dict()
    assert d["sound"]["event_id"] == "gunshot-000" and d["action"]["start"] == 1.5
    assert d["overlap"] == pytest.approx(0.5)
