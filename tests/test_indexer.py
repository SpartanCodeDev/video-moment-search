"""Tests for vms/indexer.py with fake scorers and fake media (no models, no ffmpeg)."""
import os

import numpy as np
import pytest

from vms import indexer as indexer_mod
from vms import media, models
from vms.config import load_config, with_class_overrides, with_overrides
from vms.indexer import Indexer, video_id_for

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "config.yaml")
DURATION = 5.0


class FakeClap:
    def __init__(self):
        self.calls = 0

    def score_windows(self, windows, texts, progress=None):
        self.calls += 1
        n = len(windows)
        # column j = j/10 + row/1000, so every class gets a different, predictable score
        m = np.arange(len(texts))[None, :] / 10 + np.arange(n)[:, None] / 1000
        if progress:
            progress(n // 2, n)
            progress(n, n)
        return m.astype(np.float32)


class FakeXClip:
    def __init__(self):
        self.calls = 0
        self.frames_per_clip = set()

    def score_windows(self, clips, texts, progress=None):
        self.calls += 1
        self.frames_per_clip.update(len(c) for c in clips)
        n = len(clips)
        cos = np.tile(np.arange(len(texts), dtype=np.float32) / 10, (n, 1))
        if progress:
            progress(n, n)
        return cos, cos * 100


@pytest.fixture
def cfg():
    return load_config(CONFIG, None)


@pytest.fixture
def fake_media(monkeypatch, tmp_path):
    """Replace probing/decoding with tiny synthetic data; return the path of a dummy file."""
    path = tmp_path / "video.mp4"
    path.write_bytes(b"not really a video")
    info = media.ProbeInfo(path=str(path), size_bytes=18, duration=DURATION, format_name="mov,mp4",
                           video_codec="h264", audio_codec="aac", width=64, height=64, fps=10.0,
                           format_start=0.0, video_start=0.0, audio_start=0.0)
    monkeypatch.setattr(media, "probe", lambda p: info)
    audio = np.zeros(int(DURATION * 48000), dtype=np.float32)
    audio[96000:110400] = 0.5                       # a loud bit at 2.0-2.3 s
    monkeypatch.setattr(media, "decode_audio", lambda p, sr=48000, duration=None: audio)
    frames = [np.zeros((8, 8, 3), np.uint8) for _ in range(50)]
    monkeypatch.setattr(media, "decode_video_frames", lambda p, short_side=224: (frames, np.arange(50) / 10.0))
    return str(path)


def _indexer(cfg, tmp_path, **kw):
    return Indexer(cfg, cache_dir=str(tmp_path / "cache"), device="cpu", clap=FakeClap(), xclip=FakeXClip(), **kw)


def test_index_has_all_classes(cfg, fake_media, tmp_path):
    ix = _indexer(cfg, tmp_path)
    idx = ix.index_video(fake_media)
    assert len(idx.grid) == 21 and idx.grid[-1] == 5.0
    assert set(idx.raw_scores) == set(cfg.classes)
    assert all(len(s) == 21 for s in idx.raw_scores.values())
    assert idx.video_id == video_id_for(fake_media) and idx.device == "cpu"
    assert idx.config_hash == ix.config_hash()
    assert set(idx.timings) == {"decode_s", "clap_s", "xclip_s", "total_s"}
    assert len(idx.env_db) == 500 and np.argmax(idx.env_db) == 200
    assert ix.xclip.frames_per_clip == {8}
    # dog_bark prompts are sound texts 0,1 -> mean column 0.05 at row 0
    assert idx.raw_scores["dog_bark"][0] == pytest.approx(0.05)


def test_cache_written_and_reused(cfg, fake_media, tmp_path):
    ix = _indexer(cfg, tmp_path)
    first = ix.index_video(fake_media)
    assert os.path.exists(ix.cache_path(first.video_id))
    assert not os.path.exists(ix.cache_path(first.video_id) + ".tmp")
    second = ix.index_video(fake_media)
    assert ix.clap.calls == 1 and ix.xclip.calls == 1
    assert second == first
    ix.index_video(fake_media, use_cache=False)
    assert ix.clap.calls == 2


def test_config_hash_ignores_thresholds(cfg, tmp_path):
    base = Indexer(cfg, cache_dir=str(tmp_path)).config_hash()
    assert Indexer(with_class_overrides(cfg, "gunshot", threshold=0.9, norm_lo=0.1),
                   cache_dir=str(tmp_path)).config_hash() == base
    assert Indexer(with_overrides(cfg, baseline_threshold=0.1), cache_dir=str(tmp_path)).config_hash() == base
    assert Indexer(with_class_overrides(cfg, "gunshot", prompts=["a loud bang"]),
                   cache_dir=str(tmp_path)).config_hash() != base
    assert Indexer(with_overrides(cfg, action_score_mode="softmax"), cache_dir=str(tmp_path)).config_hash() != base


def test_progress_ends_with_done(cfg, fake_media, tmp_path):
    seen = []
    _indexer(cfg, tmp_path).index_video(fake_media, progress=lambda f, s: seen.append((f, s)))
    assert seen[0] == (0.0, "decode") and seen[-1] == (1.0, "done")
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions)
    assert {s for _, s in seen} == {"decode", "clap", "xclip", "done"}
    seen.clear()
    _indexer(cfg, tmp_path).index_video(fake_media, progress=lambda f, s: seen.append((f, s)))
    assert seen == [(1.0, "done")]                  # cached


def test_softmax_mode(cfg, fake_media, tmp_path):
    idx = _indexer(with_overrides(cfg, action_score_mode="softmax"), tmp_path).index_video(fake_media)
    total = sum(np.array(idx.raw_scores[l]) for l in cfg.action_labels())
    assert np.allclose(total, 1.0)


def test_invalid_video_raises(cfg, fake_media, tmp_path, monkeypatch):
    def bad_validate(info, c):
        raise media.MediaError("Video is longer than 60 seconds.")
    monkeypatch.setattr(media, "validate", bad_validate)
    with pytest.raises(media.MediaError):
        _indexer(cfg, tmp_path).index_video(fake_media)


def test_class_score_helpers():
    texts = ["a", "b", "c"]
    m = np.array([[1.0, 3.0, 5.0], [0.0, 0.0, 0.0]])
    scores = models.class_scores(m, texts, {"x": ["a", "b"], "y": ["c"]})
    assert scores["x"].tolist() == [2.0, 0.0] and scores["y"].tolist() == [5.0, 0.0]
    soft = models.softmax_class_scores(m, texts, {"x": ["a", "b"], "y": ["c"]})
    assert np.allclose(soft["x"] + soft["y"], 1.0)
    assert soft["y"][1] == pytest.approx(1 / 3)


def test_video_id_for(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"hello")
    assert video_id_for(str(p)) == "2cf24dba5fb0a30e"
    assert indexer_mod.video_id_for(str(p)) == video_id_for(str(p))


# --- T07: gates in the indexer ----------------------------------------------------

class SpyClap(FakeClap):
    def __init__(self):
        super().__init__()
        self.lengths = []

    def score_windows(self, windows, texts, progress=None):
        self.lengths = [len(w) for w in windows]
        return super().score_windows(windows, texts, progress)


def test_clap_gets_trimmed_windows_and_gates_are_stored(cfg, fake_media, tmp_path):
    ix = Indexer(cfg, cache_dir=str(tmp_path / "c"), device="cpu", clap=SpyClap(), xclip=FakeXClip())
    idx = ix.index_video(fake_media)
    grid = idx.grid
    lengths = dict(zip(grid, ix.clap.lengths))
    assert lengths[2.0] < 48000                    # window 1.5-2.5 s holds the 2.0-2.3 s sound -> trimmed
    assert lengths[2.0] == pytest.approx(0.3 * 48000, abs=480)
    assert lengths[4.0] == 48000                   # fully silent -> unchanged
    assert len(idx.audio_db) == len(grid) and len(idx.motion) == len(grid)
    assert idx.audio_db[grid.index(2.0)] > -50 and idx.audio_db[grid.index(4.0)] < -50
    assert all(m == 0.0 for m in idx.motion)       # fake frames never change


def test_trim_off_feeds_full_windows(cfg, fake_media, tmp_path):
    ix = Indexer(with_overrides(cfg, trim_silence=False), cache_dir=str(tmp_path / "c"), device="cpu",
                 clap=SpyClap(), xclip=FakeXClip())
    ix.index_video(fake_media)
    assert set(ix.clap.lengths) == {48000}


def test_config_hash_trim_vs_motion_gate(cfg, tmp_path):
    base = Indexer(cfg, cache_dir=str(tmp_path)).config_hash()
    assert Indexer(with_overrides(cfg, trim_silence=False), cache_dir=str(tmp_path)).config_hash() != base
    assert Indexer(with_overrides(cfg, silence_floor_db=-40.0), cache_dir=str(tmp_path)).config_hash() != base
    assert Indexer(with_overrides(cfg, motion_gate=3.0), cache_dir=str(tmp_path)).config_hash() == base


def test_old_cache_without_gates_loads(cfg, fake_media, tmp_path):
    import json
    ix = _indexer(cfg, tmp_path)
    idx = ix.index_video(fake_media)
    path = ix.cache_path(idx.video_id)
    data = json.load(open(path))
    del data["audio_db"], data["motion"]
    json.dump(data, open(path, "w"))
    old = ix.load_cached(idx.video_id)
    assert old.audio_db == [] and old.motion == []


# --- T10: cache split into an audio part and a video part --------------------------

import json as _json  # noqa: E402


def _two_indexers(cfg_a, cfg_b, tmp_path):
    """Two indexers sharing one cache folder, each with its own fake scorers."""
    a = Indexer(cfg_a, cache_dir=str(tmp_path / "c"), device="cpu", clap=FakeClap(), xclip=FakeXClip())
    b = Indexer(cfg_b, cache_dir=str(tmp_path / "c"), device="cpu", clap=FakeClap(), xclip=FakeXClip())
    return a, b


def test_second_call_uses_no_scorer(cfg, fake_media, tmp_path):
    first, second = _two_indexers(cfg, cfg, tmp_path)
    first.index_video(fake_media)
    second.index_video(fake_media)
    assert (second.clap.calls, second.xclip.calls) == (0, 0)


def test_sound_prompt_change_reruns_only_clap(cfg, fake_media, tmp_path):
    changed = with_class_overrides(cfg, "gunshot", prompts=["a loud bang"])
    first, second = _two_indexers(cfg, changed, tmp_path)
    first.index_video(fake_media)
    idx = second.index_video(fake_media)
    assert (second.clap.calls, second.xclip.calls) == (1, 0)
    assert first.video_hash() == second.video_hash() and first.audio_hash() != second.audio_hash()
    assert len(idx.raw_scores["door_closing"]) == len(idx.grid)


def test_action_prompt_change_reruns_only_xclip(cfg, fake_media, tmp_path):
    changed = with_class_overrides(cfg, "door_closing", prompts=["a door shutting"])
    first, second = _two_indexers(cfg, changed, tmp_path)
    first.index_video(fake_media)
    second.index_video(fake_media)
    assert (second.clap.calls, second.xclip.calls) == (0, 1)
    assert first.audio_hash() == second.audio_hash() and first.video_hash() != second.video_hash()


@pytest.mark.parametrize("changes", [
    {"motion_gate": 3.0}, {"baseline_threshold": 0.2}, {"refine_sound_boundaries": False}])
def test_search_time_settings_rerun_nothing(cfg, fake_media, tmp_path, changes):
    first, second = _two_indexers(cfg, with_overrides(cfg, **changes), tmp_path)
    first.index_video(fake_media)
    second.index_video(fake_media)
    assert (second.clap.calls, second.xclip.calls) == (0, 0)


def test_threshold_and_norm_change_rerun_nothing(cfg, fake_media, tmp_path):
    changed = with_class_overrides(cfg, "door_closing", threshold=0.9, norm_lo=0.2, norm_hi=0.4)
    first, second = _two_indexers(cfg, changed, tmp_path)
    first.index_video(fake_media)
    second.index_video(fake_media)
    assert (second.clap.calls, second.xclip.calls) == (0, 0)


@pytest.mark.parametrize("changes, part", [
    ({"clap_padding": "pad"}, "a"), ({"trim_silence": False}, "a"), ({"silence_floor_db": -40.0}, "a"),
    ({"audio_window": 0.5}, "a"), ({"sample_rate": 44100}, "a"), ({"envelope_frame": 0.02}, "a"),
    ({"clap_model": "other/clap"}, "a"),
    ({"action_score_mode": "softmax"}, "v"), ({"video_window": 1.0}, "v"), ({"video_frames": 16}, "v"),
    ({"xclip_model": "other/xclip"}, "v"), ({"step": 0.5}, "both")])
def test_hash_contents(cfg, tmp_path, changes, part):
    base = Indexer(cfg, cache_dir=str(tmp_path))
    other = Indexer(with_overrides(cfg, **changes), cache_dir=str(tmp_path))
    audio_changed = base.audio_hash() != other.audio_hash()
    video_changed = base.video_hash() != other.video_hash()
    assert (audio_changed, video_changed) == {"a": (True, False), "v": (False, True), "both": (True, True)}[part]
    assert base.config_hash() == f"{base.audio_hash()}-{base.video_hash()}"


def test_merged_index_equals_uncached_build(cfg, fake_media, tmp_path):
    fresh = _indexer(cfg, tmp_path / "x").index_video(fake_media, use_cache=False)
    ix = _indexer(cfg, tmp_path)
    built = ix.index_video(fake_media, use_cache=False)
    os.remove(ix.cache_path(built.video_id))                # force a merge from the two parts
    merged = ix.load_cached(built.video_id)
    assert merged.raw_scores == built.raw_scores == fresh.raw_scores
    assert merged.audio_db == built.audio_db and merged.motion == built.motion and merged.env_db == built.env_db
    assert merged.to_dict() == built.to_dict()
    assert list(merged.raw_scores) == list(cfg.classes)     # same class order as v1


def test_needs_both_parts(cfg, fake_media, tmp_path):
    ix = _indexer(cfg, tmp_path)
    idx = ix.index_video(fake_media)
    os.remove(ix.part_path(idx.video_id, "v"))
    assert ix.load_cached(idx.video_id) is None
    again = ix.index_video(fake_media)
    assert (ix.clap.calls, ix.xclip.calls) == (1, 2) and again.raw_scores == idx.raw_scores


def test_old_single_file_cache_ignored(cfg, fake_media, tmp_path):
    ix = _indexer(cfg, tmp_path)
    vid = video_id_for(fake_media)
    os.makedirs(ix.cache_dir, exist_ok=True)
    with open(f"{ix.cache_dir}/{vid}_0123456789ab.json", "w") as f:     # a v1-style file
        _json.dump({"video_id": vid, "garbage": True}, f)
    assert ix.load_cached(vid) is None
    ix.index_video(fake_media)
    assert (ix.clap.calls, ix.xclip.calls) == (1, 1)


def test_parts_written_atomically(cfg, fake_media, tmp_path):
    ix = _indexer(cfg, tmp_path)
    idx = ix.index_video(fake_media)
    files = sorted(os.listdir(ix.cache_dir))
    assert not any(f.endswith(".tmp") for f in files)
    assert os.path.basename(ix.part_path(idx.video_id, "a")) in files
    assert os.path.basename(ix.part_path(idx.video_id, "v")) in files
    a = _json.load(open(ix.part_path(idx.video_id, "a")))
    v = _json.load(open(ix.part_path(idx.video_id, "v")))
    assert set(a["raw_scores"]) == set(cfg.sound_labels()) and set(v["raw_scores"]) == set(cfg.action_labels())


def test_models_loaded_before_timing(cfg, fake_media, tmp_path, monkeypatch):
    """Only the model a missing part needs is loaded, and before the clock starts."""
    loaded = []
    ix = Indexer(cfg, cache_dir=str(tmp_path / "c"), device="cpu")
    monkeypatch.setattr(ix, "_ensure_clap", lambda: (loaded.append("clap"), setattr(ix, "clap", FakeClap())))
    monkeypatch.setattr(ix, "_ensure_xclip", lambda: (loaded.append("xclip"), setattr(ix, "xclip", FakeXClip())))
    ix.index_video(fake_media)
    assert loaded == ["clap", "xclip"]
    loaded.clear()
    other = Indexer(with_class_overrides(cfg, "door_closing", prompts=["x"]), cache_dir=str(tmp_path / "c"),
                    device="cpu")
    monkeypatch.setattr(other, "_ensure_clap", lambda: loaded.append("clap"))
    monkeypatch.setattr(other, "_ensure_xclip", lambda: (loaded.append("xclip"), setattr(other, "xclip", FakeXClip())))
    other.index_video(fake_media)
    assert loaded == ["xclip"]
