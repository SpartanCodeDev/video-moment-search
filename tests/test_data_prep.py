"""Tests for T01 data preparation. CPU only, offline, no model downloads."""

import importlib.util
import os
import re
import shutil

import numpy as np
import pandas as pd
import pytest

from vms import data_prep as dp
from vms import ffmpeg_utils as ff

SR = 48000
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="ffmpeg not installed")


def _load_script():
    """Import scripts/prepare_data.py as a module (it is not a package)."""
    path = os.path.join(REPO_ROOT, "scripts", "prepare_data.py")
    spec = importlib.util.spec_from_file_location("prepare_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 1
def test_door_frame_map_places_closing_on_targets():
    m = dp.door_frame_map(273, 200)
    assert len(m) == 900
    assert m[234] == 200 and m[714] == 200
    assert m[0] == 0
    # Copy 1 covers output frames 34..306, copy 2 starts at 514: the gap holds the last frame.
    assert np.all(m[307:514] == 272)
    assert m[306] == 272 and m[514] == 0
    assert np.all(m[787:] == 272)


# 2
def test_door_frame_map_rejects_negative_offset():
    with pytest.raises(ValueError):
        dp.door_frame_map(273, 240)


# 3
def test_door_ground_truth_closings_only():
    ann = {"fps": 30, "closing_start_frame": 200, "closing_end_frame": 247,
           "opening_start_frame": None, "opening_end_frame": None}
    rows = dp.door_ground_truth(ann)
    assert [r["event_id"] for r in rows] == ["gt-door-0", "gt-door-1"]
    assert all(r["kind"] == "action" and r["label"] == "door_closing" for r in rows)
    assert rows[0]["start"] == 7.8 and rows[0]["end"] == pytest.approx(7.8 + 47 / 30)
    assert rows[1]["start"] == 23.8 and rows[1]["end"] == pytest.approx(23.8 + 47 / 30)


def test_door_ground_truth_with_opening():
    ann = {"fps": 30, "closing_start_frame": 200, "closing_end_frame": 247,
           "opening_start_frame": 50, "opening_end_frame": 90}
    rows = dp.door_ground_truth(ann)
    aux = [r for r in rows if r["kind"] == "aux"]
    assert [r["event_id"] for r in aux] == ["gt-open-0", "gt-open-1"]
    assert aux[0]["start"] == pytest.approx(7.8 - 150 / 30)
    assert aux[0]["end"] == pytest.approx(7.8 - 110 / 30)


def _bursts(starts, length=0.2, total=3.0, seed=0):
    """Silence with white-noise bursts of `length` s at each start time."""
    rng = np.random.default_rng(seed)
    x = np.zeros(int(total * SR), dtype=np.float32)
    for s in starts:
        i0, i1 = int(round(s * SR)), int(round((s + length) * SR))
        x[i0:i1] = rng.uniform(-0.5, 0.5, i1 - i0)
    return x


# 4
def test_find_segments_three_bursts():
    segs = dp.find_segments(_bursts([0.5, 1.0, 2.0]), SR)
    assert len(segs) == 3
    for (start, end), expected in zip(segs, [0.5, 1.0, 2.0]):
        assert abs(start - expected) <= 0.011
        assert abs(end - (expected + 0.2)) <= 0.011


# 5
def test_place_sounds_uses_onset_offset():
    asset = np.ones(4800, dtype=np.float32)
    track = dp.place_sounds(30 * SR, SR, asset, [24.1], onset_offset=0.02)
    assert np.flatnonzero(track)[0] == round(24.08 * SR)


# 6
def test_measure_sound_intervals_synthetic():
    rng = np.random.default_rng(1)
    asset = np.zeros(int(0.5 * SR), dtype=np.float32)
    asset[int(0.02 * SR):int(0.32 * SR)] = rng.uniform(-0.7, 0.7, int(0.30 * SR))
    track = dp.place_sounds(30 * SR, SR, asset, [8.3, 24.3], onset_offset=0.02)
    intervals = dp.measure_sound_intervals(track, SR, [8.3, 24.3], asset_duration=0.5)
    for (start, end), onset in zip(intervals, [8.3, 24.3]):
        assert abs(start - onset) <= 0.011
        assert abs(end - (onset + 0.30)) <= 0.011


# 7
def test_generate_queries_rules():
    ann = {"fps": 30, "closing_start_frame": 200, "closing_end_frame": 247,
           "opening_start_frame": None, "opening_end_frame": None}
    clips = pd.DataFrame([
        {"clip_id": "val_gun_A_pos_08.0", "split": "val", "audio_ids": "gun_A"},
        {"clip_id": "val_gun_A_neg_12.0", "split": "val", "audio_ids": "gun_A"},
        {"clip_id": "val_bark_A_two", "split": "val", "audio_ids": "bark_A"},
        {"clip_id": "test_door_silent", "split": "test", "audio_ids": ""},
    ])
    sounds = {"val_gun_A_pos_08.0": ("gunshot", [(8.0, 8.4)]),
              "val_gun_A_neg_12.0": ("gunshot", [(12.0, 12.4)]),
              "val_bark_A_two": ("dog_bark", [(8.3, 8.6), (24.3, 24.6)])}
    rows = []
    for clip_id in clips["clip_id"]:
        for r in dp.door_ground_truth(ann):
            rows.append({**r, "clip_id": clip_id})
        label, ivals = sounds.get(clip_id, (None, []))
        for k, (s, e) in enumerate(ivals):
            rows.append({"clip_id": clip_id, "event_id": f"gt-snd-{k}", "label": label,
                         "kind": "sound", "start": s, "end": e, "method": "measured_waveform"})
    q = dp.generate_queries(clips, pd.DataFrame(rows)).set_index("query_id")

    assert q.groupby("clip_id").size().to_dict() == {
        "val_gun_A_pos_08.0": 3, "val_gun_A_neg_12.0": 3, "val_bark_A_two": 3, "test_door_silent": 2}
    assert q.loc["val_gun_A_pos_08.0__0", "qtype"] == "positive"
    assert q.loc["val_gun_A_pos_08.0__0", "expected_event_ids"] == "gt-snd-0"
    assert q.loc["val_gun_A_neg_12.0__0", "qtype"] == "wrong_time"
    assert q.loc["val_gun_A_neg_12.0__0", "expected_event_ids"] == ""
    assert q.loc["val_bark_A_two__0", "expected_event_ids"] == "gt-snd-0;gt-snd-1"
    assert q.loc["val_bark_A_two__0", "sound_label"] == "dog_bark"
    assert q.loc["val_bark_A_two__1", "qtype"] == "absent_sound"
    assert q.loc["val_bark_A_two__1", "sound_label"] == "gunshot"
    assert q.loc["val_bark_A_two__2", "qtype"] == "absent_action"
    assert q.loc["val_bark_A_two__2", "action_label"] == "person_waving"
    silent = q[q["clip_id"] == "test_door_silent"]
    assert set(silent["qtype"]) == {"absent_sound"}
    assert set(silent["sound_label"]) == {"gunshot", "dog_bark"}
    # Every query uses exactly one connector word.
    for text in q["text"]:
        words = re.findall(r"[a-z']+", text.lower())
        assert words.count("while") + words.count("when") == 1


# 8
def test_clip_specs():
    specs = dp.clip_specs()
    ids = [s["clip_id"] for s in specs]
    assert len(specs) == 29 and len(set(ids)) == 29
    assert sum(s["split"] == "val" for s in specs) == 10
    assert sum(s["split"] == "test" for s in specs) == 19
    for s in specs:
        if s["asset_id"] is None:
            assert s["clip_id"] == "test_door_silent"
        else:
            assert re.fullmatch(rf"{s['split']}_{s['asset_id']}_[a-z]+(_[a-z]+|_\d\d\.\d)?", s["clip_id"])
            assert s["asset_id"].endswith("_A" if s["split"] == "val" else "_B")


# 9
def test_all_stops_when_sources_missing(tmp_path, monkeypatch, capsys):
    script = _load_script()
    calls = []
    monkeypatch.setattr(dp, "download_sources", lambda raw_dir: ["door_r211.webm"])
    monkeypatch.setattr(dp, "fetch_license_info", lambda out_path: {})
    monkeypatch.setattr(dp, "build_door_clip", lambda *a, **k: calls.append("door-build"))
    monkeypatch.setattr(script, "step_door_build", lambda root: calls.append("door-build"))
    with pytest.raises(SystemExit) as exc:
        script.main(["all", "--root", str(tmp_path)])
    assert "missing" in str(exc.value.code)
    assert "door_r211.webm" in str(exc.value.code)
    assert calls == []


def test_all_needs_annotation(tmp_path, monkeypatch):
    script = _load_script()
    monkeypatch.setattr(dp, "download_sources", lambda raw_dir: [])
    monkeypatch.setattr(dp, "fetch_license_info", lambda out_path: {})
    with pytest.raises(SystemExit) as exc:
        script.main(["all", "--root", str(tmp_path)])
    assert "Run notebook 01 first" in str(exc.value.code)


# 10
@needs_ffmpeg
def test_encode_and_decode_roundtrip(tmp_path):
    frames = np.random.default_rng(0).integers(0, 255, (30, 64, 64, 3), dtype=np.uint8)
    audio = (0.3 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)).astype(np.float32)
    out = str(tmp_path / "clip.mp4")
    ff.encode_video_with_audio(frames, 30, audio, SR, out)
    probe = ff.ffprobe_json(out)
    codecs = {s["codec_type"]: s["codec_name"] for s in probe["streams"]}
    assert codecs == {"video": "h264", "audio": "aac"}
    assert abs(float(probe["format"]["duration"]) - 1.0) <= 0.05
    decoded = ff.decode_audio_mono(out, SR)
    assert abs(len(decoded) - SR) <= 1100


@needs_ffmpeg
def test_failed_ffmpeg_leaves_no_output_file(tmp_path):
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError):
        ff.mux_audio(str(tmp_path / "does_not_exist.mp4"), np.zeros(SR, np.float32), SR, str(out))
    assert list(tmp_path.iterdir()) == []
