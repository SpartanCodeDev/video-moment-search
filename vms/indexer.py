"""Turn an MP4 into a VideoIndex (raw scores for every class + loudness envelope).

Indexing is the slow part (two neural networks over every 0.25-s grid point), so
results are cached as JSON per (video id, config hash). Thresholds and norms are
NOT part of the hash: they are applied later, at search time.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from types import SimpleNamespace

import numpy as np

from vms import media
from vms import models
from vms.config import AppConfig
from vms.events import grid_times
from vms.refine import rms_envelope_db
from vms.types import VideoIndex


def video_id_for(path: str) -> str:
    """First 16 hex characters of the SHA-256 of the file (same file -> same id)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def window_audio_db(env_db: np.ndarray, frame: float, grid, window: float) -> list[float]:
    """Per grid point: the loudest 10-ms envelope frame starting inside [t - window/2, t + window/2).

    -200.0 when no frame falls inside (e.g. a window completely past the end).
    """
    out = []
    for t in grid:
        i0 = max(0, math.ceil((t - window / 2) / frame - 1e-9))
        i1 = min(len(env_db), math.ceil((t + window / 2) / frame - 1e-9))
        out.append(float(np.max(env_db[i0:i1])) if i1 > i0 else -200.0)
    return out


def _unique(items: list[str]) -> list[str]:
    """Remove duplicates, keep the first occurrence order."""
    return list(dict.fromkeys(items))


class Indexer:
    """Builds and caches VideoIndex objects. Models load lazily (or are injected in tests)."""

    def __init__(self, cfg: AppConfig, cache_dir: str = "/content/vms_cache",
                 device: str | None = None, clap=None, xclip=None):
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.device = device
        self.clap = clap
        self.xclip = xclip
        self._model_lock = threading.Lock()    # warm-up thread, worker thread and searches may all ask for models

    # -- models ---------------------------------------------------------------

    def load_models(self) -> None:
        """Create both scorers now (call once at start-up as a warm-up)."""
        with self._model_lock:
            if self.device is None:
                self.device = models.pick_device()
            if self.clap is None:
                self.clap = models.ClapScorer(self.cfg.clap_model, self.device,
                                              self.cfg.clap_padding, self.cfg.clap_batch_size)
            if self.xclip is None:
                self.xclip = models.XClipScorer(self.cfg.xclip_model, self.device,
                                                self.cfg.xclip_batch_size)

    def text_encoders(self):
        """The two scorers (attributes `clap` and `xclip`), created if needed.

        Free-text search embeds the query text with them (T21).
        """
        self.load_models()
        return SimpleNamespace(clap=self.clap, xclip=self.xclip)

    @property
    def models_loaded(self) -> bool:
        return self.clap is not None and self.xclip is not None

    # -- cache ----------------------------------------------------------------

    def config_hash(self) -> str:
        """Hash of every setting that changes the raw scores (not thresholds/norms)."""
        c = self.cfg
        key = {
            "clap_model": c.clap_model, "xclip_model": c.xclip_model,
            "step": c.step, "audio_window": c.audio_window, "video_window": c.video_window,
            "video_frames": c.video_frames, "sample_rate": c.sample_rate,
            "clap_padding": c.clap_padding, "action_score_mode": c.action_score_mode,
            # Silence trimming changes what CLAP hears. motion_gate is NOT here: it is used at search time.
            "trim_silence": c.trim_silence, "silence_floor_db": c.silence_floor_db,
            "prompts": {label: cls.prompts for label, cls in c.classes.items()},
            # Version 2 also stores the window embeddings (.npy files) used by free-text search.
            "index_version": 2,
        }
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]

    def cache_path(self, video_id: str) -> str:
        return f"{self.cache_dir}/{video_id}_{self.config_hash()}.json"

    def embedding_paths(self, video_id: str) -> tuple[str, str]:
        """(audio, video) .npy paths next to the JSON cache: <json path without .json>.audio.npy / .video.npy."""
        base = self.cache_path(video_id)[:-len(".json")]
        return base + ".audio.npy", base + ".video.npy"

    def load_cached(self, video_id: str) -> VideoIndex | None:
        """The cached index, or None unless the JSON and both embedding files exist."""
        path = self.cache_path(video_id)
        audio_path, video_path = self.embedding_paths(video_id)
        if not all(os.path.exists(p) for p in (path, audio_path, video_path)):
            return None
        with open(path) as f:
            index = VideoIndex.from_dict(json.load(f))
        index.audio_emb = np.load(audio_path).astype(np.float32)    # stored as float16 to save space
        index.video_emb = np.load(video_path).astype(np.float32)
        return index

    def _save(self, index: VideoIndex) -> None:
        """Write the cache atomically: a crash never leaves half a file.

        The .npy files go first and the JSON last, so a JSON file on disk means the rest is complete.
        """
        os.makedirs(self.cache_dir, exist_ok=True)
        path = self.cache_path(index.video_id)
        for emb, final in zip((index.audio_emb, index.video_emb), self.embedding_paths(index.video_id)):
            if emb is None:
                continue
            with open(final + ".tmp", "wb") as f:
                np.save(f, np.asarray(emb, dtype=np.float16))
            os.replace(final + ".tmp", final)
        with open(path + ".tmp", "w") as f:
            json.dump(index.to_dict(), f)
        os.replace(path + ".tmp", path)

    # -- indexing -------------------------------------------------------------

    def _prompts(self, kind: str) -> dict[str, list[str]]:
        return {label: cls.prompts for label, cls in self.cfg.classes.items() if cls.kind == kind}

    def index_video(self, path: str, video_id: str | None = None, progress=None,
                    use_cache: bool = True) -> VideoIndex:
        """Validate, decode, score and cache one video. progress(fraction, stage) is optional."""
        report = progress or (lambda fraction, stage: None)
        video_id = video_id or video_id_for(path)
        if use_cache:
            cached = self.load_cached(video_id)
            if cached is not None:
                report(1.0, "done")
                return cached

        cfg = self.cfg
        t_start = time.perf_counter()
        report(0.0, "decode")
        info = media.probe(path)
        media.validate(info, cfg)
        duration = info.duration
        audio = media.decode_audio(path, cfg.sample_rate, duration)
        env_db = rms_envelope_db(audio, cfg.sample_rate, cfg.envelope_frame)
        frames, pts = media.decode_video_frames(path)
        if len(frames) == 0:
            raise media.MediaError("The video has no frames.")
        grid = grid_times(duration, cfg.step)
        t_decoded = time.perf_counter()
        report(0.1, "decode")

        self.load_models()

        # Sounds: one 1-s audio window per grid point, scored by CLAP.
        sound_prompts = self._prompts("sound")
        sound_texts = _unique([p for ps in sound_prompts.values() for p in ps])
        windows = [media.audio_window(audio, cfg.sample_rate, t, cfg.audio_window) for t in grid]
        audio_db = window_audio_db(env_db, cfg.envelope_frame, grid, cfg.audio_window)
        if cfg.trim_silence:
            windows = [media.trim_to_audible(w, cfg.sample_rate, cfg.silence_floor_db) for w in windows]
        audio_emb = self.clap.embed_windows(
            windows, progress=lambda done, total: report(0.1 + 0.3 * done / total, "clap"))
        clap_matrix = audio_emb @ self.clap.embed_text(sound_texts).T   # cosine, as score_windows computes it
        raw = models.class_scores(clap_matrix, sound_texts, sound_prompts)
        t_clap = time.perf_counter()

        # Actions: one 8-frame clip per grid point, scored by X-CLIP.
        action_prompts = self._prompts("action")
        action_texts = _unique([p for ps in action_prompts.values() for p in ps])
        clips = [[frames[i] for i in media.frame_indices_for_window(
                    pts, t, cfg.video_window, cfg.video_frames)] for t in grid]
        motion = [media.window_motion(clip) for clip in clips]
        cosine, logits, video_emb = self.xclip.score_and_embed(
            clips, action_texts,
            progress=lambda done, total: report(0.4 + 0.6 * done / total, "xclip"))
        if cfg.action_score_mode == "softmax":
            raw.update(models.softmax_class_scores(logits, action_texts, action_prompts))
        else:
            raw.update(models.class_scores(cosine, action_texts, action_prompts))
        t_end = time.perf_counter()

        index = VideoIndex(
            video_id=video_id, duration=duration, step=cfg.step,
            grid=[float(t) for t in grid],
            raw_scores={label: np.asarray(raw[label], dtype=float).tolist() for label in cfg.classes},
            env_frame=cfg.envelope_frame, env_db=env_db.tolist(),
            config_hash=self.config_hash(),
            timings={"decode_s": t_decoded - t_start, "clap_s": t_clap - t_decoded,
                     "xclip_s": t_end - t_clap, "total_s": t_end - t_start},
            device=self.device or "",
            audio_db=audio_db, motion=motion,
            audio_emb=np.asarray(audio_emb, dtype=np.float32),
            video_emb=np.asarray(video_emb, dtype=np.float32),
        )
        self._save(index)
        report(1.0, "done")
        return index
