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
    }
