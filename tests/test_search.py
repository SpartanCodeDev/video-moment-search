"""Tests for vms/search.py (PLAN §8) — replicates the scope document's evidence."""
import json
import os

import numpy as np
import pytest

from vms.config import load_config, with_overrides
from vms.events import grid_times
from vms.search import class_events, search
from vms.types import Event, VideoIndex

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "config.yaml")
QUERY = "Find the dog bark while the door closes"


@pytest.fixture
def cfg():
    return load_config(CONFIG, None)


def _door_index(bark):
    doors = [Event("gt-door-0", "door_closing", 7.8, 9.367, 1.0),
             Event("gt-door-1", "door_closing", 23.8, 25.367, 1.0)]
    return VideoIndex(video_id="abc", duration=30.0, step=0.25, grid=grid_times(30.0, 0.25).tolist(),
                      raw_scores={}, supplied_events={"dog_bark": [Event("gt-snd-0", "dog_bark", *bark, 1.0)],
                                                      "door_closing": doors})


def test_bark_during_closing_matches(cfg):
    r = search(_door_index((24.1, 24.6)), QUERY, cfg)
    assert r["supported"] and r["method"] == "overlap" and r["message"] is None
    assert r["query"] == {"text": QUERY, "sound": "dog_bark", "action": "door_closing", "connector": "while"}
    assert len(r["results"]) == 1
    res = r["results"][0]
    assert (res["sound"]["start"], res["sound"]["end"]) == (24.1, 24.6)
    assert (res["action"]["start"], res["action"]["end"]) == (23.8, 25.367)
    assert res["overlap"] == pytest.approx(0.5)


def test_bark_at_wrong_time_no_match(cfg):
    r = search(_door_index((27.1, 27.6)), QUERY, cfg)
    assert r["results"] == [] and r["message"] == "No match found."


def test_supplied_events_are_never_refined(cfg):
    index = _door_index((24.1, 24.6))
    index.env_db = [-100.0] * 3000
    index.env_db[2420:2440] = [0.0] * 20                 # loud 24.2-24.4 s
    assert class_events(index, "dog_bark", cfg)[0].start == 24.1


def _scored_index():
    """5-s video: gunshot scored at 2.0 s, door closing scored over 2.5-3.0 s,
    real gunshot sound (envelope) at 2.3-2.6 s."""
    grid = grid_times(5.0, 0.25)
    gun = np.zeros(len(grid))
    gun[8] = 0.5                                          # t=2.0 -> normalized 0.83 (lo 0, hi .6)
    door = np.full(len(grid), 0.15)
    door[10:13] = 0.3                                     # t=2.5..3.0 -> normalized 0.75
    env = np.full(500, -100.0)
    env[230:260] = 0.0
    return VideoIndex(video_id="v", duration=5.0, step=0.25, grid=grid.tolist(),
                      raw_scores={"gunshot": gun.tolist(), "door_closing": door.tolist()},
                      env_db=env.tolist())


def test_score_path_without_refinement(cfg):
    cfg = with_overrides(cfg, refine_sound_boundaries=False)
    index = _scored_index()
    sounds = class_events(index, "gunshot", cfg)
    assert [(e.event_id, e.start, e.end) for e in sounds] == [("gunshot-000", 1.875, 2.125)]
    assert [(e.start, e.end) for e in class_events(index, "door_closing", cfg)] == [(2.375, 3.125)]
    r = search(index, "find the gunshot while the door closes", cfg)
    assert r["results"] == []                               # 1.875-2.125 vs 2.375-3.125: no overlap


def test_refinement_happens_before_matching(cfg):
    r = search(_scored_index(), "find the gunshot while the door closes", cfg)
    assert len(r["results"]) == 1
    s = r["results"][0]["sound"]
    assert s["event_id"] == "gunshot-000"
    assert s["start"] == pytest.approx(2.3) and s["end"] == pytest.approx(2.6)
    assert r["results"][0]["overlap"] == pytest.approx(0.225)


def test_actions_are_not_refined(cfg):
    events = class_events(_scored_index(), "door_closing", cfg)
    assert [(e.start, e.end) for e in events] == [(2.375, 3.125)]


def test_baseline_method_runs(cfg):
    index = _scored_index()
    r = search(index, "find the gunshot while the door closes", with_overrides(cfg, refine_sound_boundaries=False),
               method="baseline")
    assert r["method"] == "baseline" and r["supported"]
    # averages: t=2.0 -> (.83+0)/2, t=2.5..3.0 -> (0+.75)/2 ... nothing >= 0.5
    assert r["results"] == [] and r["message"] == "No match found."
    cfg2 = with_overrides(cfg, baseline_threshold=0.35)
    r = search(index, "find the gunshot while the door closes", cfg2, method="baseline")
    assert [x["sound"]["event_id"] for x in r["results"]] == ["joint-000", "joint-001"]
    # refinement is on in cfg2: the first joint sound (1.875-2.125) snaps to the envelope burst
    assert r["results"][0]["sound"]["start"] == pytest.approx(2.3)
    assert r["results"][0]["action"]["start"] == 1.875


def test_unknown_method(cfg):
    with pytest.raises(ValueError):
        search(_door_index((24.1, 24.6)), QUERY, cfg, method="magic")


def test_unsupported_query_shape(cfg):
    r = search(_door_index((24.1, 24.6)), "find the cat", cfg)
    assert r == {"supported": False, "message": r["message"], "example": cfg.example_query,
                 "vocabulary": {"sounds": ["dog bark", "gunshot", "handclap", "bell"],
                                "actions": ["door closing", "person sitting down", "person waving"]}}
    assert r["message"].startswith("Sorry")


def test_video_index_round_trip():
    index = _scored_index()
    index.supplied_events = {"dog_bark": [Event("gt-snd-0", "dog_bark", 1.0, 1.5, 1.0)]}
    index.timings = {"total": 1.5}
    back = VideoIndex.from_dict(json.loads(json.dumps(index.to_dict())))
    assert back == index


# --- T07: gates ----------------------------------------------------------------

from vms.search import gated_norm_scores  # noqa: E402


def _gated_index():
    """5-s video where the silent / static windows have the HIGHEST raw scores (the notebook 02 problem).

    Real gunshot at 2.0 s (raw .45), silence elsewhere (raw .55). Real closing at 2.0-2.5 s (raw .3),
    frozen frames at 0-1 s (raw .34).
    """
    grid = grid_times(5.0, 0.25)
    audible = np.isclose(grid, 2.0)
    moving = (grid >= 2.0) & (grid <= 2.5)
    gun = np.where(audible, 0.45, 0.55)
    door = np.where(moving, 0.30, np.where(grid <= 1.0, 0.34, 0.16))
    return VideoIndex(video_id="g", duration=5.0, step=0.25, grid=grid.tolist(),
                      raw_scores={"gunshot": gun.tolist(), "door_closing": door.tolist()},
                      audio_db=np.where(audible, -10.0, -200.0).tolist(),
                      motion=np.where(moving, 5.0, 0.0).tolist())


def test_gated_norm_scores(cfg):
    index = _gated_index()
    gun = gated_norm_scores(index, "gunshot", cfg)
    assert np.all(gun[~np.isclose(index.grid, 2.0)] == 0.0) and gun[8] == pytest.approx(0.75)
    door = gated_norm_scores(index, "door_closing", cfg)
    moving = np.asarray(index.motion) >= cfg.motion_gate
    assert np.all(door[~moving] == 0.0) and np.all(door[moving] > 0)


def test_old_index_is_not_gated(cfg):
    index = _gated_index()
    index.audio_db, index.motion = [], []
    assert np.all(gated_norm_scores(index, "gunshot", cfg) > 0)


@pytest.mark.parametrize("method", ["overlap", "baseline"])
def test_no_events_inside_gated_windows(cfg, method):
    cfg = with_overrides(cfg, refine_sound_boundaries=False, baseline_threshold=0.5)
    index = _gated_index()
    r = search(index, "find the gunshot while the door closes", cfg, method=method)
    assert len(r["results"]) == 1
    s = r["results"][0]["sound"]
    assert (s["start"], s["end"]) == (1.875, 2.125)
    a = r["results"][0]["action"]
    assert a["start"] >= 1.875 and a["end"] <= 2.625


def test_gates_never_touch_supplied_events(cfg):
    index = _gated_index()
    index.supplied_events = {"gunshot": [Event("gt-snd-0", "gunshot", 4.0, 4.3, 1.0)]}
    assert [(e.start, e.end) for e in class_events(index, "gunshot", cfg)] == [(4.0, 4.3)]


# ---- T19: timeline in the search response (display only) ----

@pytest.mark.parametrize("method", ["overlap", "baseline"])
def test_timeline_shapes(cfg, method):
    index = _scored_index()
    r = search(index, "Find the gunshot while the door closes", cfg, method)
    tl = r["timeline"]
    n = len(index.grid)
    assert tl["duration"] == index.duration and len(tl["grid"]) == n
    for role, label in (("sound", "gunshot"), ("action", "door_closing")):
        lane = tl[role]
        assert lane["label"] == label and len(lane["scores"]) == n
        assert lane["threshold"] == cfg.classes[label].threshold
        assert all(0.0 <= v <= 1.0 for v in lane["scores"])
        assert lane["events"] == [e.to_dict() for e in class_events(index, label, cfg)]
    assert ("joint" in tl) == (method == "baseline")
    if method == "baseline":
        assert len(tl["joint"]["scores"]) == n and tl["joint"]["threshold"] == cfg.baseline_threshold
    json.dumps(r)                                       # the API must be able to send it


def test_timeline_with_supplied_events(cfg):
    r = search(_door_index((24.1, 24.6)), QUERY, cfg)
    tl = r["timeline"]
    assert tl["sound"]["scores"] == [] and tl["action"]["scores"] == []
    assert tl["sound"]["events"][0]["start"] == 24.1 and len(tl["action"]["events"]) == 2


def test_timeline_does_not_change_results(cfg):
    index = _scored_index()
    for method in ("overlap", "baseline"):
        r = search(index, "Find the gunshot while the door closes", cfg, method)
        keys = {"supported", "method", "query", "results", "message", "timeline"}
        assert set(r) == keys
