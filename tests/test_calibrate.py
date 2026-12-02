"""Tests for vms/calibrate.py with synthetic VideoIndex objects (no models, offline)."""
import json
import math
import os

import numpy as np
import pandas as pd
import pytest

from vms import calibrate as cal
from vms import media
from vms.config import load_config, with_class_overrides
from vms.events import grid_times
from vms.types import VideoIndex

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "config.yaml")
STEP, DURATION = 0.25, 6.0


@pytest.fixture
def cfg():
    """Config where raw = normalized for the calibrated classes (lo 0, hi 1)."""
    c = load_config(CONFIG, None)
    for label in cal.CALIBRATED:
        c = with_class_overrides(c, label, norm_lo=0.0, norm_hi=1.0)
    return c


# --- auc / bin_mask / norm_stats ---------------------------------------------

def test_auc():
    assert cal.auc(np.array([3, 4]), np.array([1, 2])) == 1.0
    assert cal.auc(np.array([1, 2]), np.array([3, 4])) == 0.0
    assert cal.auc(np.array([1, 1]), np.array([1, 1])) == 0.5
    assert cal.auc(np.array([2, 1]), np.array([1])) == 0.75
    assert math.isnan(cal.auc(np.array([]), np.array([1.0])))
    assert math.isnan(cal.auc(np.array([1.0]), np.array([])))


def test_bin_mask_edges():
    grid = np.array([0.0, 0.25, 0.5, 0.75])
    # bins: [-.125,.125] [.125,.375] [.375,.625] [.625,.875]
    assert cal.bin_mask(grid, [(0.375, 0.625)], STEP).tolist() == [False, False, True, False]  # touching = out
    assert cal.bin_mask(grid, [(0.3, 0.4)], STEP).tolist() == [False, True, True, False]
    assert cal.bin_mask(grid, [], STEP).tolist() == [False] * 4
    assert cal.bin_mask(grid, [(0.0, 0.1), (0.7, 0.8)], STEP).tolist() == [True, False, False, True]


def _index(vid, raw):
    grid = grid_times(DURATION, STEP)
    full = {label: [0.0] * len(grid) for label in ["dog_bark", "gunshot", "handclap", "bell", "door_closing",
                                                   "person_sitting_down", "person_waving"]}
    full.update({k: list(v) for k, v in raw.items()})
    return VideoIndex(video_id=vid, duration=DURATION, step=STEP, grid=grid.tolist(), raw_scores=full)


def test_norm_stats(cfg):
    a = _index("a", {"gunshot": np.linspace(0, 1, 25)})
    b = _index("b", {"gunshot": np.linspace(0, 1, 25)})
    lo, hi = cal.norm_stats({"a": a, "b": b}, "gunshot", cfg)
    assert lo == pytest.approx(np.percentile(np.tile(np.linspace(0, 1, 25), 2), 1))
    assert hi == pytest.approx(np.percentile(np.tile(np.linspace(0, 1, 25), 2), 99))
    flat_lo, flat_hi = cal.norm_stats({"a": _index("a", {"gunshot": [0.3] * 25})}, "gunshot", cfg)
    assert flat_lo < 0.3 < flat_hi


# --- synthetic val set ---------------------------------------------------------
# Door "closes" over 1.5-3.0 s (raw 0.72) and "opens" over 0.5-1.0 s (raw 0.5 -> must not count).
# Clip "pos": gunshot at 2.0 s (raw 0.62, noise 0.3) during the closing  -> positive.
# Clip "wrong": gunshot at 0.75 s, during the opening                     -> wrong_time.
# Right answer: 0.5 < θ_door <= 0.72 -> 0.7 (ties -> higher); 0.3 < θ_gunshot <= 0.62 -> 0.6.

def _door_raw(grid):
    door = np.full(len(grid), 0.1)
    door[(grid >= 1.5) & (grid <= 3.0)] = 0.72
    door[(grid >= 0.5) & (grid <= 1.0)] = 0.5
    return door


def _gun_raw(grid, at):
    gun = np.full(len(grid), 0.3)
    gun[np.isclose(grid, at)] = 0.62
    return gun


@pytest.fixture
def val_set():
    grid = grid_times(DURATION, STEP)
    indexes = {"pos": _index("pos", {"door_closing": _door_raw(grid), "gunshot": _gun_raw(grid, 2.0)}),
               "wrong": _index("wrong", {"door_closing": _door_raw(grid), "gunshot": _gun_raw(grid, 0.75)})}
    ev = []
    for cid, snd in (("pos", (1.9, 2.1)), ("wrong", (0.65, 0.85))):
        ev.append({"clip_id": cid, "event_id": "gt-door-0", "label": "door_closing", "kind": "action",
                   "start": 1.5, "end": 3.0, "method": "x"})
        ev.append({"clip_id": cid, "event_id": "gt-snd-0", "label": "gunshot", "kind": "sound",
                   "start": snd[0], "end": snd[1], "method": "x"})
    events = pd.DataFrame(ev)
    text = "Find the gunshot sound while the door closes"
    queries = pd.DataFrame([
        {"query_id": "pos__0", "clip_id": "pos", "split": "val", "text": text, "sound_label": "gunshot",
         "action_label": "door_closing", "qtype": "positive", "expected_event_ids": "gt-snd-0"},
        {"query_id": "wrong__0", "clip_id": "wrong", "split": "val", "text": text, "sound_label": "gunshot",
         "action_label": "door_closing", "qtype": "wrong_time", "expected_event_ids": ""},
    ])
    return indexes, queries, events


def test_search_thresholds_finds_obvious_values(cfg, val_set):
    indexes, queries, events = val_set
    tuned, top10 = cal.search_thresholds(indexes, queries, events, cfg)
    assert tuned.classes["door_closing"].threshold == 0.7
    assert tuned.classes["gunshot"].threshold == 0.6
    assert tuned.refine_sound_boundaries is True             # no envelope: on/off tie -> on
    assert tuned.classes["dog_bark"].threshold == cfg.classes["dog_bark"].threshold  # no dog queries
    assert len(top10) == 10 and top10.iloc[0]["total"] == 1.0
    m = cal.compute_query_metrics(cal.run_queries(indexes, queries, events, tuned, "overlap"))
    assert (m["positive_retrieval"], m["false_match_rate"]) == (1.0, 0.0)


def test_choose_baseline_threshold(cfg, val_set):
    indexes, queries, events = val_set
    # b = (n_S + n_A)/2: 0.67 at the true shot, 0.51 elsewhere in the closing, 0.56 at the wrong shot.
    # PR = 1 needs 0.51 < θ <= 0.67; FMR = 0 needs θ > 0.56 -> {0.6, 0.65}; ties -> higher θ.
    theta, table = cal.choose_baseline_threshold(indexes, queries, events, cfg, target_pr=1.0)
    assert theta == 0.65
    assert len(table) == 19
    row = table[table["theta_base"] == 0.55].iloc[0]
    assert (row["positive_retrieval"], row["false_match_rate"]) == (1.0, 1.0)


def test_run_queries_skips_test_rows(cfg, val_set):
    indexes, queries, events = val_set
    leak = queries.iloc[[0]].assign(query_id="test_x__0", clip_id="test_clip_not_indexed", split="test")
    mixed = pd.concat([queries, leak], ignore_index=True)
    outcomes = cal.run_queries(indexes, mixed, events, cfg, "overlap")   # would KeyError if read
    assert [o.query_id for o in outcomes] == ["pos__0", "wrong__0"]
    wrong = outcomes[1]
    assert wrong.sound_detected is not None and wrong.action_detected is not None


def test_objective_nan_is_worst():
    assert cal.objective({"positive_retrieval": float("nan"), "false_match_rate": 0.0,
                          "instance_f1": 0.5})[0] == -math.inf
    assert cal.objective({"positive_retrieval": 1.0, "false_match_rate": 0.25,
                          "instance_f1": float("nan")}) == (0.75, -math.inf)


def test_write_calibration_round_trip(cfg, tmp_path):
    settings = {"door_prompts": ["a door closing"], "clap_padding": "pad", "action_score_mode": "softmax"}
    tuned = with_class_overrides(cfg, "gunshot", threshold=0.65, norm_lo=0.02, norm_hi=0.41)
    path = str(tmp_path / "calibration.json")
    data = cal.write_calibration(path, tuned, settings, {"overlap": {"instance_f1": float("nan")}})
    assert data["split_used"] == "val" and data["val_summary"]["overlap"]["instance_f1"] is None
    json.load(open(path))                                       # valid JSON (no NaN tokens)
    loaded = load_config(CONFIG, path)
    assert {l for l, c in loaded.classes.items() if c.calibrated} == set(cal.CALIBRATED)
    g = loaded.classes["gunshot"]
    assert (g.threshold, g.norm_lo, g.norm_hi) == (0.65, 0.02, 0.41)
    assert loaded.classes["door_closing"].prompts == ["a door closing"]
    assert (loaded.clap_padding, loaded.action_score_mode) == ("pad", "softmax")


# --- diagnostics with fake models ------------------------------------------------

def test_choose_settings_rules():
    door = pd.DataFrame([
        {"prompt_set": "sliding", "prompts": ["s"], "auc_closing_vs_rest": 0.8},
        {"prompt_set": "default", "prompts": ["d1", "d2"], "auc_closing_vs_rest": 0.8},
        {"prompt_set": "contrast", "prompts": ["c"], "auc_closing_vs_rest": 0.99},
    ])
    clap = pd.DataFrame([{"padding": "repeatpad", "class": "gunshot", "auc": 0.9},
                         {"padding": "pad", "class": "gunshot", "auc": 0.9}])
    mode = pd.DataFrame([{"mode": "cosine", "auc": 0.7}, {"mode": "softmax", "auc": 0.7}])
    assert cal.choose_settings(door, clap, mode) == {
        "door_prompts": ["d1", "d2"], "clap_padding": "repeatpad", "action_score_mode": "cosine"}
    door.loc[0, "auc_closing_vs_rest"] = 0.85
    clap.loc[1, "auc"] = 0.95
    mode.loc[1, "auc"] = 0.75
    assert cal.choose_settings(door, clap, mode) == {
        "door_prompts": ["s"], "clap_padding": "pad", "action_score_mode": "softmax"}


class FakeXClip:
    """Column j of the cosine matrix = 1 if the text contains 'closing' and the clip is a closing clip."""
    def score_windows(self, clips, texts, progress=None):
        is_closing = np.array([c[0][0, 0, 0] == 255 for c in clips], dtype=float)
        cos = np.stack([is_closing * (1.0 if "closing" in t or "shut" in t else 0.2) for t in texts], axis=1)
        return cos.astype(np.float32), (cos * 50).astype(np.float32)


class FakeClap:
    def __init__(self, padding):
        self.padding = padding

    def score_windows(self, windows, texts, progress=None):
        loud = np.array([np.abs(w).max() for w in windows])
        return np.stack([loud if "gun" in t else np.zeros_like(loud) for t in texts], axis=1).astype(np.float32)


@pytest.fixture
def fake_media(monkeypatch):
    pts = np.arange(60) / 10.0                                   # 10 fps, 6 s
    frames = [np.full((4, 4, 3), 255 if 1.5 <= t <= 3.0 else 0, np.uint8) for t in pts]
    audio = np.zeros(int(DURATION * 48000), np.float32)
    audio[96000:100800] = 0.7                                    # 2.0-2.1 s
    info = media.ProbeInfo("x.mp4", 1, DURATION, "mp4", "h264", "aac", 4, 4, 10.0, 0.0, 0.0, 0.0)
    monkeypatch.setattr(media, "probe", lambda p: info)
    monkeypatch.setattr(media, "decode_video_frames", lambda p, short_side=224: (frames, pts))
    monkeypatch.setattr(media, "decode_audio", lambda p, sr=48000, duration=None: audio)


def test_diagnostics_with_fakes(cfg, fake_media):
    sets = cfg.diagnostics["door_prompt_sets"]
    door = cal.diag_door_prompts(FakeXClip(), "x.mp4", sets, ["sliding train doors opening"],
                                 [(1.5, 3.0)], [(0.5, 1.0)], cfg)
    assert list(door["prompt_set"]) == list(sets) + ["contrast"]
    default = door[door["prompt_set"] == "default"].iloc[0]
    assert default["auc_closing_vs_rest"] > 0.5 and default["mean_closing"] > default["mean_stationary"]
    assert len(door.attrs["series"]["default"]) == len(door.attrs["grid"]) == 25

    mode = cal.diag_action_mode(FakeXClip(), "x.mp4", [(1.5, 3.0)], cfg)
    assert list(mode["mode"]) == ["cosine", "softmax"] and mode["auc"].notna().all()

    events = pd.DataFrame([{"clip_id": "c1", "event_id": "gt-snd-0", "label": "gunshot", "kind": "sound",
                            "start": 2.0, "end": 2.1, "method": "x"}])
    clap = cal.diag_clap_padding(FakeClap, {"c1": "x.mp4"}, events, cfg)
    assert list(clap["padding"]) == ["repeatpad", "pad"] and set(clap["class"]) == {"gunshot"}
    assert (clap["auc"] > 0.9).all()


# --- T07: gates in calibration -------------------------------------------------------

def test_norm_stats_ignores_gated_windows(cfg):
    grid = grid_times(DURATION, STEP)
    ix = _index("a", {"gunshot": np.where(grid < 3.0, 0.9, 0.1)})
    ix.audio_db = np.where(grid < 3.0, -200.0, -10.0).tolist()          # loud part only from 3.0 s
    lo, hi = cal.norm_stats({"a": ix}, "gunshot", cfg)
    assert lo == pytest.approx(0.1 - 1e-3) and hi == pytest.approx(0.1 + 1e-3)   # flat -> widened
    ix.audio_db = [-200.0] * 24 + [-10.0]                                # < 10 audible values -> all values
    lo, hi = cal.norm_stats({"a": ix}, "gunshot", cfg)
    assert (lo, hi) == (pytest.approx(0.1), pytest.approx(0.9))


def test_diag_motion_gate_picks_expected(cfg):
    grid = grid_times(DURATION, STEP)
    closing = (grid >= 1.5) & (grid <= 3.0)
    frozen = grid < 1.0
    door = np.where(frozen, 0.9, np.where(closing, 0.6, 0.2))           # frozen frames score highest
    motion = np.where(frozen, 0.1, np.where(closing, 3.0, 0.6))
    ix = _index("val_gun_A_x", {"door_closing": door})
    ix.motion = motion.tolist()
    events = pd.DataFrame([
        {"clip_id": "val_gun_A_x", "event_id": "gt-door-0", "label": "door_closing", "kind": "action",
         "start": 1.5, "end": 3.0, "method": "x"},
        {"clip_id": "val_gun_A_x", "event_id": "gt-open-0", "label": "door_opening", "kind": "aux",
         "start": 4.0, "end": 4.5, "method": "x"}])
    df = cal.diag_motion_gate({"val_gun_A_x": ix}, events, cfg)
    assert list(df["motion_gate"]) == [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    # gates 0.25 and 0.5 already remove the frozen frames (AUC 1.0); 1.0 and 2.0 also tie -> smallest = 0.25
    assert cal.choose_motion_gate(df) == 0.25
    row = df[df["motion_gate"] == 0.25].iloc[0]
    assert row["auc"] == 1.0 and row["closing_kept"] == 1.0 and row["opening_kept"] == 1.0
    assert df[df["motion_gate"] == 4.0].iloc[0]["closing_kept"] == 0.0


def test_gate_stats_groups(cfg):
    grid = grid_times(DURATION, STEP)
    gun_clip = _index("val_gun_A_pos", {"gunshot": np.where(grid == 2.0, 0.4, 0.9)})
    gun_clip.audio_db = np.where(grid == 2.0, -10.0, -200.0).tolist()
    bark_clip = _index("val_bark_A_pos", {"gunshot": np.full(len(grid), 0.2)})
    bark_clip.audio_db = np.where(grid == 3.0, -10.0, -200.0).tolist()
    stats = cal.gate_stats({"val_gun_A_pos": gun_clip, "val_bark_A_pos": bark_clip}, cfg)
    g = stats[(stats["class"] == "gunshot") & (stats["clips"] == "gun")].iloc[0]
    assert (g["n_windows"], g["max"]) == (1, 0.4)
    b = stats[(stats["class"] == "gunshot") & (stats["clips"] == "bark")].iloc[0]
    assert (b["n_windows"], b["max"]) == (1, 0.2)


def test_write_calibration_has_motion_gate(cfg, tmp_path):
    path = str(tmp_path / "c.json")
    cal.write_calibration(path, cfg, {"motion_gate": 0.5}, {})
    assert load_config(CONFIG, path).motion_gate == 0.5
