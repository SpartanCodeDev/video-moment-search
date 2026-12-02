"""Tests for vms/refine.py (PLAN §4.4)."""
import os

import numpy as np
import pytest

from vms.config import load_config
from vms.refine import refine_event, refine_interval, rms_envelope_db
from vms.types import Event

FRAME = 0.01
CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "config.yaml")


def _env(burst_start=2.0, burst_len=0.3, total=5.0):
    env = np.full(int(round(total / FRAME)), -100.0)
    i0 = int(round(burst_start / FRAME))
    env[i0:i0 + int(round(burst_len / FRAME))] = 0.0
    return env


def test_refine_snaps_to_burst():
    start, end = refine_interval(_env(), FRAME, 1.875, 2.125)
    assert start == pytest.approx(2.0, abs=0.011) and end == pytest.approx(2.3, abs=0.011)


def test_silent_region_unchanged():
    assert refine_interval(_env(), FRAME, 3.5, 4.0) == (3.5, 4.0)


def test_search_pad_clipped_at_clip_start():
    start, end = refine_interval(_env(burst_start=0.1), FRAME, 0.0, 0.125)
    assert start == pytest.approx(0.1, abs=0.011) and end == pytest.approx(0.4, abs=0.011)


def test_burst_outside_search_region_ignored():
    # Burst at 2.0 s, event at 0.5-0.75 s: region [0, 1.25] is silent -> unchanged.
    assert refine_interval(_env(), FRAME, 0.5, 0.75) == (0.5, 0.75)


def test_rms_envelope_db():
    sr = 48000
    audio = np.concatenate([np.zeros(sr // 100), np.ones(sr // 100)])
    env = rms_envelope_db(audio, sr)
    assert len(env) == 2 and env[0] < -150 and env[1] == pytest.approx(0.0, abs=1e-6)


def test_refine_event_keeps_id_and_score():
    cfg = load_config(CONFIG, None)
    ev = refine_event(Event("gunshot-000", "gunshot", 1.875, 2.125, 0.8), _env(), FRAME, cfg)
    assert (ev.event_id, ev.label, ev.score) == ("gunshot-000", "gunshot", 0.8)
    assert ev.start == pytest.approx(2.0, abs=0.011) and ev.end == pytest.approx(2.3, abs=0.011)
