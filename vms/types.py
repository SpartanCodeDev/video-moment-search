"""Small data containers shared by every part of the system (PLAN §4, §6, §8)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Event:
    """One detected (or ground-truth) event: a labelled time interval with a score."""
    event_id: str
    label: str
    start: float
    end: float
    score: float

    def to_dict(self) -> dict:
        return {"event_id": self.event_id, "label": self.label,
                "start": float(self.start), "end": float(self.end), "score": float(self.score)}

    @staticmethod
    def from_dict(d: dict) -> "Event":
        return Event(event_id=d["event_id"], label=d["label"], start=float(d["start"]),
                     end=float(d["end"]), score=float(d["score"]))


@dataclass(frozen=True)
class ParsedQuery:
    """Result of parsing a user's text query (PLAN §5)."""
    supported: bool
    text: str
    sound_label: str | None = None
    action_label: str | None = None
    connector: str | None = None
    message: str | None = None
    example: str | None = None


@dataclass(frozen=True)
class MatchResult:
    """One search result: a sound event and the action event it overlaps."""
    sound: Event
    action: Event | None
    overlap: float

    def to_dict(self) -> dict:
        return {"sound": self.sound.to_dict(),
                "action": self.action.to_dict() if self.action is not None else None,
                "overlap": float(self.overlap)}


@dataclass
class VideoIndex:
    """Everything the search needs about one video, computed once by the indexer.

    raw_scores holds, for each class label, one raw score per grid point (PLAN §4.1).
    If supplied_events is set, those events are used instead of score-derived ones
    for the labels it contains (handy for tests and for ground-truth checks).
    """
    video_id: str
    duration: float
    step: float
    grid: list[float]
    raw_scores: dict[str, list[float]]
    env_frame: float = 0.01
    env_db: list[float] = field(default_factory=list)
    config_hash: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    device: str = ""
    supplied_events: dict[str, list[Event]] | None = None
    # Gates (PLAN §4.5), one value per grid point. Empty = old cache = no gating.
    audio_db: list[float] = field(default_factory=list)   # loudest 10-ms frame in the 1-s audio window
    motion: list[float] = field(default_factory=list)     # mean frame difference in the video window
    # Free-text search (T21): one L2-normalized embedding per grid point. Runtime only: they live in
    # .npy files next to the JSON cache, never in to_dict / from_dict. compare=False keeps == working.
    audio_emb: np.ndarray | None = field(default=None, compare=False, repr=False)   # (K, D) CLAP
    video_emb: np.ndarray | None = field(default=None, compare=False, repr=False)   # (K, D) X-CLIP

    def to_dict(self) -> dict:
        """Plain JSON-safe dict (lists of floats, events as dicts)."""
        supplied = None
        if self.supplied_events is not None:
            supplied = {label: [e.to_dict() for e in events]
                        for label, events in self.supplied_events.items()}
        return {
            "video_id": self.video_id,
            "duration": float(self.duration),
            "step": float(self.step),
            "grid": [float(t) for t in self.grid],
            "raw_scores": {label: [float(s) for s in scores]
                           for label, scores in self.raw_scores.items()},
            "env_frame": float(self.env_frame),
            "env_db": [float(v) for v in self.env_db],
            "config_hash": self.config_hash,
            "timings": {k: float(v) for k, v in self.timings.items()},
            "device": self.device,
            "supplied_events": supplied,
            "audio_db": [float(v) for v in self.audio_db],
            "motion": [float(v) for v in self.motion],
        }

    @staticmethod
    def from_dict(d: dict) -> "VideoIndex":
        supplied = d.get("supplied_events")
        if supplied is not None:
            supplied = {label: [Event.from_dict(e) for e in events]
                        for label, events in supplied.items()}
        return VideoIndex(
            video_id=d["video_id"],
            duration=float(d["duration"]),
            step=float(d["step"]),
            grid=[float(t) for t in d["grid"]],
            raw_scores={label: [float(s) for s in scores]
                        for label, scores in d["raw_scores"].items()},
            env_frame=float(d.get("env_frame", 0.01)),
            env_db=[float(v) for v in d.get("env_db", [])],
            config_hash=d.get("config_hash", ""),
            timings={k: float(v) for k, v in d.get("timings", {}).items()},
            device=d.get("device", ""),
            supplied_events=supplied,
            audio_db=[float(v) for v in d.get("audio_db", [])],   # missing in old caches
            motion=[float(v) for v in d.get("motion", [])],
        )
