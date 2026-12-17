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


DIM = 4


def _unit(rows):
    rows = np.asarray(rows, dtype=np.float32)
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class FakeClap:
    """Embeds window i as a predictable unit vector, so every class gets a different, predictable score."""

    logit_scale = 14.3

    def __init__(self):
        self.calls = 0

    def embed_windows(self, windows, progress=None):
        self.calls += 1
        n = len(windows)
        if progress:
            progress(n // 2, n)
            progress(n, n)
        return _unit([[1.0, i / 100, 0.0, 0.0] for i in range(n)])

    def embed_text(self, texts):
        return _unit([[1.0, j / 10, 0.0, 0.0] for j in range(len(texts))])

    def score_windows(self, windows, texts, progress=None):
        return self.embed_windows(windows, progress) @ self.embed_text(texts).T


class FakeXClip:
    logit_scale = 100.0

    def __init__(self):
        self.calls = 0
        self.frames_per_clip = set()

    def score_and_embed(self, clips, texts, progress=None):
        self.calls += 1
        self.frames_per_clip.update(len(c) for c in clips)
        n = len(clips)
        cos = np.tile(np.arange(len(texts), dtype=np.float32) / 10, (n, 1))
        if progress:
            progress(n, n)
        return cos, cos * 100, _unit([[0.0, 1.0, i / 100, 0.0] for i in range(n)])

    def score_windows(self, clips, texts, progress=None):
        cos, logits, _ = self.score_and_embed(clips, texts, progress)
        return cos, logits

    def embed_text(self, texts):
        return _unit([[0.0, 1.0, j / 10, 0.0] for j in range(len(texts))])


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
    # dog_bark prompts are sound texts 0,1 -> the mean of window 0's cosines with those two texts
    clap = FakeClap()
    expected = (clap.embed_windows([None] * 21)[0] @ clap.embed_text(["a", "b"]).T).mean()
    assert idx.raw_scores["dog_bark"][0] == pytest.approx(float(expected), abs=1e-6)
    assert idx.audio_emb.shape == (21, DIM) and idx.video_emb.shape == (21, DIM)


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

    def embed_windows(self, windows, progress=None):
        self.lengths = [len(w) for w in windows]
        return super().embed_windows(windows, progress)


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


# --- T21: embeddings next to the JSON cache -----------------------------------------

def test_embeddings_saved_and_reloaded(cfg, fake_media, tmp_path):
    import json
    ix = _indexer(cfg, tmp_path)
    first = ix.index_video(fake_media)
    audio_path, video_path = ix.embedding_paths(first.video_id)
    json_path = ix.cache_path(first.video_id)
    assert audio_path == json_path[:-len(".json")] + ".audio.npy"
    assert video_path == json_path[:-len(".json")] + ".video.npy"
    assert os.path.exists(audio_path) and os.path.exists(video_path)
    assert sorted(f for f in os.listdir(ix.cache_dir) if f.endswith(".tmp")) == []
    assert np.load(audio_path).dtype == np.float16
    again = Indexer(cfg, cache_dir=ix.cache_dir, device="cpu").load_cached(first.video_id)   # no models needed
    assert again.audio_emb.dtype == np.float32 and again.video_emb.dtype == np.float32
    assert np.allclose(again.audio_emb, first.audio_emb, atol=1e-3)
    assert np.allclose(again.video_emb, first.video_emb, atol=1e-3)
    assert again == first                                      # embeddings do not take part in ==
    data = json.load(open(json_path))
    assert "audio_emb" not in data and "video_emb" not in data and "audio_emb" not in first.to_dict()


@pytest.mark.parametrize("which", [0, 1])
def test_cache_without_npy_files_is_ignored(cfg, fake_media, tmp_path, which):
    ix = _indexer(cfg, tmp_path)
    idx = ix.index_video(fake_media)
    os.remove(ix.embedding_paths(idx.video_id)[which])
    assert ix.load_cached(idx.video_id) is None
    ix.index_video(fake_media)                                 # analysed again, files written again
    assert ix.clap.calls == 2 and all(os.path.exists(p) for p in ix.embedding_paths(idx.video_id))


def test_text_encoders_are_the_scorers(cfg, tmp_path):
    ix = _indexer(cfg, tmp_path)
    enc = ix.text_encoders()
    assert enc.clap is ix.clap and enc.xclip is ix.xclip


def test_index_version_is_part_of_the_hash(cfg, tmp_path, monkeypatch):
    import hashlib
    import json
    ix = Indexer(cfg, cache_dir=str(tmp_path))
    real = hashlib.sha256
    seen = {}

    def spy(data=b""):
        seen["key"] = json.loads(data)
        return real(data)
    monkeypatch.setattr(hashlib, "sha256", spy)
    ix.config_hash()
    assert seen["key"]["index_version"] == 2
