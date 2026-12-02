"""Optional sound-boundary refinement with the audio loudness envelope (PLAN §4.4).

The models score 1-s audio windows, so score-derived sound events are coarse
(multiples of 0.25 s). The loudness envelope (10 ms frames) shows where the
sound really starts and ends, so we snap the event edges to it.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from vms.config import AppConfig
from vms.types import Event


def rms_envelope_db(audio: np.ndarray, sr: int, frame: float = 0.01) -> np.ndarray:
    """Loudness per non-overlapping frame in dB: 20*log10(rms + 1e-10).

    A last partial frame is zero-padded.
    """
    n = int(round(frame * sr))
    count = math.ceil(len(audio) / n) if len(audio) else 0
    padded = np.zeros(count * n, dtype=np.float64)
    padded[:len(audio)] = audio
    rms = np.sqrt((padded.reshape(count, n) ** 2).mean(axis=1))
    return 20 * np.log10(rms + 1e-10)


def refine_interval(env_db, frame: float, start: float, end: float,
                    db_below_peak: float = 20.0, search_pad: float = 0.5,
                    floor_db: float = -60.0) -> tuple[float, float]:
    """Snap [start, end] to the loud part of the envelope around it.

    Frame i covers [i*frame, (i+1)*frame). We look at frames touching
    [start - search_pad, end + search_pad] (clipped to the envelope). If the
    loudest frame there is below floor_db (silence), nothing changes. Otherwise the
    new interval runs from the first to the last frame at or above
    max(peak - db_below_peak, floor_db).
    """
    env = np.asarray(env_db, dtype=np.float64)
    i0 = max(0, math.floor((start - search_pad) / frame + 1e-9))
    i1 = min(len(env), math.ceil((end + search_pad) / frame - 1e-9))
    if i1 <= i0:
        return start, end
    region = env[i0:i1]
    peak = region.max()
    if peak < floor_db:
        return start, end
    loud = np.flatnonzero(region >= max(peak - db_below_peak, floor_db))
    return (i0 + loud[0]) * frame, (i0 + loud[-1] + 1) * frame


def refine_event(event: Event, env_db, frame: float, cfg: AppConfig) -> Event:
    """Same event (id, label, score) with refined start/end."""
    start, end = refine_interval(env_db, frame, event.start, event.end,
                                 db_below_peak=cfg.refine_db_below_peak,
                                 search_pad=cfg.refine_search_pad,
                                 floor_db=cfg.refine_floor_db)
    return dataclasses.replace(event, start=float(start), end=float(end))
