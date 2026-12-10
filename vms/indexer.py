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
import time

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

    # -- models ---------------------------------------------------------------

    def load_models(self) -> None:
        """Create both scorers now (call once at start-up as a warm-up)."""
        self._ensure_clap()
        self._ensure_xclip()

    def _ensure_device(self) -> None:
        if self.device is None:
            self.device = models.pick_device()

    def _ensure_clap(self) -> None:
        if self.clap is None:
            self._ensure_device()
            self.clap = models.ClapScorer(self.cfg.clap_model, self.device,
                                          self.cfg.clap_padding, self.cfg.clap_batch_size)

    def _ensure_xclip(self) -> None:
        if self.xclip is None:
            self._ensure_device()
            self.xclip = models.XClipScorer(self.cfg.xclip_model, self.device,
                                            self.cfg.xclip_batch_size)

    @property
    def models_loaded(self) -> bool:
        return self.clap is not None and self.xclip is not None

    # -- cache ----------------------------------------------------------------
    # The index has an AUDIO part (sound scores, loudness) and a VIDEO part
    # (action scores, motion). Each part has its own hash and cache file, so
    # changing a sound setting re-runs only the sound model, and vice versa.
    # Thresholds, norms and gates are NOT in any hash: they are used at search time.
    # Later v2 cards add their switches here (T12 -> video_hash, T14 -> audio_hash).

    @staticmethod
    def _hash(key: dict) -> str:
        return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]

    def audio_hash(self) -> str:
        """Everything that changes the audio part: grid, audio windows, envelope, CLAP settings, sound prompts."""
        c = self.cfg
        return self._hash({
            "step": c.step, "audio_window": c.audio_window, "sample_rate": c.sample_rate,
            "envelope_frame": c.envelope_frame,           # env_db and audio_db are stored in this part
            "sound_backend": "clap",                      # T14 replaces this with the config switch
            "clap_model": c.clap_model, "clap_padding": c.clap_padding,
            "trim_silence": c.trim_silence, "silence_floor_db": c.silence_floor_db,
            "prompts": {l: cls.prompts for l, cls in c.classes.items() if cls.kind == "sound"},
        })

    def video_hash(self) -> str:
        """Everything that changes the video part: grid, video windows, X-CLIP settings, action prompts."""
        c = self.cfg
        return self._hash({
            "step": c.step, "video_window": c.video_window, "video_frames": c.video_frames,
            "xclip_model": c.xclip_model, "action_score_mode": c.action_score_mode,
            "prompts": {l: cls.prompts for l, cls in c.classes.items() if cls.kind == "action"},
        })

    def config_hash(self) -> str:
        """Both parts together: "<audio_hash>-<video_hash>"."""
        return f"{self.audio_hash()}-{self.video_hash()}"

    def part_path(self, video_id: str, part: str) -> str:
        """Cache file of one part: part "a" (audio) or "v" (video)."""
        h = self.audio_hash() if part == "a" else self.video_hash()
        return f"{self.cache_dir}/{video_id}_{part}_{h}.json"

    def cache_path(self, video_id: str) -> str:
        """Merged copy of the whole index (same format as v1), kept next to the two parts."""
        return f"{self.cache_dir}/{video_id}_{self.config_hash()}.json"

    def _read(self, path: str) -> dict | None:
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)

    def _write(self, path: str, data: dict) -> None:
        """Write atomically: a crash never leaves half a JSON file."""
        os.makedirs(self.cache_dir, exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(data, f)
        os.replace(path + ".tmp", path)

    def _merge(self, video_id: str, a: dict, v: dict) -> VideoIndex | None:
        """One VideoIndex from the two parts (None if they do not belong together)."""
        if a["grid"] != v["grid"]:
            return None
        raw = {**a["raw_scores"], **v["raw_scores"]}
        ta, tv = a["timings"], v["timings"]
        return VideoIndex(
            video_id=video_id, duration=a["duration"], step=a["step"], grid=a["grid"],
            raw_scores={label: raw[label] for label in self.cfg.classes},   # config order, as in v1
            env_frame=a["env_frame"], env_db=a["env_db"], config_hash=self.config_hash(),
            timings={"decode_s": ta["decode_s"] + tv["decode_s"], "clap_s": ta["clap_s"],
                     "xclip_s": tv["xclip_s"],
                     "total_s": ta["decode_s"] + ta["clap_s"] + tv["decode_s"] + tv["xclip_s"]},
            device=a.get("device") or v.get("device") or "",
            audio_db=a["audio_db"], motion=v["motion"],
        )

    def load_cached(self, video_id: str) -> VideoIndex | None:
        """The cached index, only if BOTH parts exist (old single-file v1 caches are ignored)."""
        a = self._read(self.part_path(video_id, "a"))
        v = self._read(self.part_path(video_id, "v"))
        if a is None or v is None:
            return None
        merged = self._read(self.cache_path(video_id))
        if merged is not None:
            return VideoIndex.from_dict(merged)
        index = self._merge(video_id, a, v)
        if index is not None:
            self._write(self.cache_path(video_id), index.to_dict())
        return index

    # -- indexing -------------------------------------------------------------

    def _prompts(self, kind: str) -> dict[str, list[str]]:
        return {label: cls.prompts for label, cls in self.cfg.classes.items() if cls.kind == kind}

    def _index_audio(self, path: str, duration: float, grid, report) -> dict:
        """Audio part: decode audio, loudness, CLAP sound scores."""
        cfg = self.cfg
        t0 = time.perf_counter()
        audio = media.decode_audio(path, cfg.sample_rate, duration)
        env_db = rms_envelope_db(audio, cfg.sample_rate, cfg.envelope_frame)
        windows = [media.audio_window(audio, cfg.sample_rate, t, cfg.audio_window) for t in grid]
        audio_db = window_audio_db(env_db, cfg.envelope_frame, grid, cfg.audio_window)
        if cfg.trim_silence:
            windows = [media.trim_to_audible(w, cfg.sample_rate, cfg.silence_floor_db) for w in windows]
        t1 = time.perf_counter()
        report(0.1, "decode")
        sound_prompts = self._prompts("sound")
        sound_texts = _unique([p for ps in sound_prompts.values() for p in ps])
        matrix = self.clap.score_windows(
            windows, sound_texts, progress=lambda done, total: report(0.1 + 0.3 * done / total, "clap"))
        raw = models.class_scores(matrix, sound_texts, sound_prompts)
        t2 = time.perf_counter()
        return {"duration": duration, "step": cfg.step, "grid": [float(t) for t in grid],
                "raw_scores": {l: np.asarray(raw[l], dtype=float).tolist() for l in sound_prompts},
                "env_frame": cfg.envelope_frame, "env_db": env_db.tolist(), "audio_db": audio_db,
                "timings": {"decode_s": t1 - t0, "clap_s": t2 - t1}, "device": self.device or ""}

    def _index_video(self, path: str, grid, report) -> dict:
        """Video part: decode frames, motion, X-CLIP action scores."""
        cfg = self.cfg
        t0 = time.perf_counter()
        frames, pts = media.decode_video_frames(path)
        if len(frames) == 0:
            raise media.MediaError("The video has no frames.")
        clips = [[frames[i] for i in media.frame_indices_for_window(
                    pts, t, cfg.video_window, cfg.video_frames)] for t in grid]
        motion = [media.window_motion(clip) for clip in clips]
        t1 = time.perf_counter()
        action_prompts = self._prompts("action")
        action_texts = _unique([p for ps in action_prompts.values() for p in ps])
        cosine, logits = self.xclip.score_windows(
            clips, action_texts, progress=lambda done, total: report(0.4 + 0.6 * done / total, "xclip"))
        if cfg.action_score_mode == "softmax":
            raw = models.softmax_class_scores(logits, action_texts, action_prompts)
        else:
            raw = models.class_scores(cosine, action_texts, action_prompts)
        t2 = time.perf_counter()
        return {"grid": [float(t) for t in grid],
                "raw_scores": {l: np.asarray(raw[l], dtype=float).tolist() for l in action_prompts},
                "motion": motion, "timings": {"decode_s": t1 - t0, "xclip_s": t2 - t1},
                "device": self.device or ""}

    def index_video(self, path: str, video_id: str | None = None, progress=None,
                    use_cache: bool = True) -> VideoIndex:
        """Validate, then compute (or load) the audio and video parts, merge and cache them.

        progress(fraction, stage) is optional. Only the missing part's model runs.
        """
        report = progress or (lambda fraction, stage: None)
        video_id = video_id or video_id_for(path)
        a = self._read(self.part_path(video_id, "a")) if use_cache else None
        v = self._read(self.part_path(video_id, "v")) if use_cache else None
        if a is not None and v is not None:
            cached = self.load_cached(video_id)
            if cached is not None:
                report(1.0, "done")
                return cached
            v = None                                  # parts do not fit together: redo the video part

        # Load the needed models BEFORE any timing starts (timings must not include model loading).
        if a is None:
            self._ensure_clap()
        if v is None:
            self._ensure_xclip()

        report(0.0, "decode")
        info = media.probe(path)
        media.validate(info, self.cfg)
        grid = grid_times(info.duration, self.cfg.step)
        if a is None:
            a = self._index_audio(path, info.duration, grid, report)
            self._write(self.part_path(video_id, "a"), a)
        if v is None:
            v = self._index_video(path, grid, report)
            self._write(self.part_path(video_id, "v"), v)
        index = self._merge(video_id, a, v)
        self._write(self.cache_path(video_id), index.to_dict())
        report(1.0, "done")
        return index
