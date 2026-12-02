"""Tests for vms/config.py."""
import json
import os

import pytest

from vms.config import load_config, with_class_overrides, with_overrides

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "configs", "config.yaml")


@pytest.fixture
def cfg():
    return load_config(CONFIG, None)


def test_loads_yaml(cfg):
    assert len(cfg.classes) == 7
    assert cfg.sound_labels() == ["dog_bark", "gunshot", "handclap", "bell"]
    assert cfg.action_labels() == ["door_closing", "person_sitting_down", "person_waving"]
    assert cfg.step == 0.25 and cfg.sample_rate == 48000 and cfg.connectors == ["while", "when"]
    assert not any(c.calibrated for c in cfg.classes.values())


def test_missing_calibration_file_is_ignored(tmp_path):
    cfg = load_config(CONFIG, str(tmp_path / "nope.json"))
    assert cfg.classes["gunshot"].threshold == 0.5


def test_calibration_overrides(tmp_path):
    cal = {"frozen_at": "2026-12-02T20:00:00", "split_used": "val", "clap_padding": "pad",
           "action_score_mode": "softmax", "refine_sound_boundaries": False, "baseline_threshold": 0.45,
           "classes": {"gunshot": {"norm": {"lo": 0.02, "hi": 0.41}, "threshold": 0.6,
                                   "prompts": ["a loud gunshot"]}},
           "val_summary": {}}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(cal))
    cfg = load_config(CONFIG, str(path))
    g = cfg.classes["gunshot"]
    assert (g.norm_lo, g.norm_hi, g.threshold, g.prompts, g.calibrated) == (0.02, 0.41, 0.6, ["a loud gunshot"], True)
    assert cfg.classes["dog_bark"].calibrated is False
    assert cfg.clap_padding == "pad" and cfg.action_score_mode == "softmax"
    assert cfg.refine_sound_boundaries is False and cfg.baseline_threshold == 0.45


def test_unknown_class_in_calibration(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"classes": {"cat_meow": {"threshold": 0.5}}}))
    with pytest.raises(ValueError):
        load_config(CONFIG, str(path))


def test_override_helpers_copy(cfg):
    new = with_overrides(cfg, baseline_threshold=0.7)
    assert new.baseline_threshold == 0.7 and cfg.baseline_threshold == 0.5
    new = with_class_overrides(cfg, "gunshot", threshold=0.9)
    assert new.classes["gunshot"].threshold == 0.9 and cfg.classes["gunshot"].threshold == 0.5


def test_gate_settings(cfg, tmp_path):
    assert (cfg.trim_silence, cfg.silence_floor_db, cfg.motion_gate) == (True, -50.0, 1.0)
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"motion_gate": 2, "silence_floor_db": -45}))
    c = load_config(CONFIG, str(path))
    assert (c.motion_gate, c.silence_floor_db) == (2.0, -45.0)
