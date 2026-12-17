"""Search entry point shared by the API, calibration and evaluation (PLAN §8)."""

from __future__ import annotations

import dataclasses

import numpy as np

from vms.baseline import baseline_search
from vms.config import AppConfig
from vms.events import normalize, scores_to_events
from vms.matcher import match_events
from vms.query import parse_query
from vms.refine import refine_event
from vms.types import Event, VideoIndex

METHODS = ("overlap", "baseline")
NO_MATCH = "No match found."


def gated_norm_scores(index: VideoIndex, label: str, cfg: AppConfig) -> np.ndarray:
    """Normalized scores (PLAN §4.2) with the gates of PLAN §4.5 applied.

    A sound cannot be heard in a silent window, and an action cannot happen in a
    window where nothing moves, so the score there is forced to 0. Old indexes
    without audio_db / motion are not gated.
    """
    c = cfg.classes[label]
    scores = normalize(index.raw_scores[label], c.norm_lo, c.norm_hi)
    if c.kind == "sound" and len(index.audio_db) > 0:
        scores[np.asarray(index.audio_db) < cfg.silence_floor_db] = 0.0
    elif c.kind == "action" and len(index.motion) > 0:
        scores[np.asarray(index.motion) < cfg.motion_gate] = 0.0
    return scores


def _should_refine(index: VideoIndex, cfg: AppConfig) -> bool:
    return bool(cfg.refine_sound_boundaries and len(index.env_db) > 0)


def class_events(index: VideoIndex, label: str, cfg: AppConfig) -> list[Event]:
    """Events of one class in this video.

    Supplied events (if any for this label) are used as they are, never refined.
    Otherwise events come from the scores; sound events are then refined with the
    loudness envelope when that option is on (before any matching).
    """
    if index.supplied_events is not None and label in index.supplied_events:
        return list(index.supplied_events[label])
    c = cfg.classes[label]
    events = scores_to_events(gated_norm_scores(index, label, cfg), index.grid, c.threshold,
                              label, index.step, index.duration)
    if c.kind == "sound" and _should_refine(index, cfg):
        events = [refine_event(e, index.env_db, index.env_frame, cfg) for e in events]
    return events


def timeline_for(index: VideoIndex, sound_label: str, action_label: str, cfg: AppConfig,
                 method: str = "overlap") -> dict:
    """What the web page draws under the video (T19): per lane the gated normalized scores,
    the threshold and the detected events, exactly as the search used them.

    Display only: it never changes a search result. A label with supplied events (tests)
    or without raw scores gets an empty score list.
    """
    def has_scores(label: str) -> bool:
        supplied = index.supplied_events is not None and label in index.supplied_events
        return not supplied and label in index.raw_scores

    def scores(label: str) -> list[float]:
        return [round(float(x), 4) for x in gated_norm_scores(index, label, cfg)] if has_scores(label) else []

    def lane(label: str) -> dict:
        c = cfg.classes[label]
        return {"label": label, "display": c.display, "threshold": float(c.threshold),
                "scores": scores(label), "events": [e.to_dict() for e in class_events(index, label, cfg)]}

    timeline = {"duration": float(index.duration), "grid": [round(float(t), 4) for t in index.grid],
                "sound": lane(sound_label), "action": lane(action_label)}
    if method == "baseline":
        joint = []
        if has_scores(sound_label) and has_scores(action_label):
            avg = (gated_norm_scores(index, sound_label, cfg) + gated_norm_scores(index, action_label, cfg)) / 2
            joint = [round(float(x), 4) for x in avg]
        timeline["joint"] = {"threshold": float(cfg.baseline_threshold), "scores": joint}
    return timeline


def _unsupported_response(parsed, cfg: AppConfig) -> dict:
    return {"supported": False, "message": parsed.message, "example": parsed.example,
            "vocabulary": {"sounds": [cfg.classes[l].display for l in cfg.sound_labels()],
                           "actions": [cfg.classes[l].display for l in cfg.action_labels()]}}


def search(index: VideoIndex, text: str, cfg: AppConfig, method: str = "overlap") -> dict:
    """Answer a text query on an indexed video with the chosen method."""
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}' (use one of {METHODS})")
    parsed = parse_query(text, cfg)
    if not parsed.supported:
        return _unsupported_response(parsed, cfg)
    s_label, a_label = parsed.sound_label, parsed.action_label

    if method == "overlap":
        results = match_events(class_events(index, s_label, cfg),
                               class_events(index, a_label, cfg))
    else:
        results = baseline_search(gated_norm_scores(index, s_label, cfg),
                                  gated_norm_scores(index, a_label, cfg),
                                  index.grid, cfg.baseline_threshold, index.step, index.duration,
                                  s_label, a_label)
        if _should_refine(index, cfg):
            # Same refinement as the main method, applied to the sound interval only.
            results = [dataclasses.replace(r, sound=refine_event(r.sound, index.env_db,
                                                                 index.env_frame, cfg))
                       for r in results]

    return {
        "supported": True,
        "method": method,
        "query": {"text": text, "sound": s_label, "action": a_label,
                  "connector": parsed.connector},
        "results": [r.to_dict() for r in results],
        "message": None if results else NO_MATCH,
        "timeline": timeline_for(index, s_label, a_label, cfg, method),
    }
