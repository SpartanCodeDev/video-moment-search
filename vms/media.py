"""Check and decode an uploaded MP4 so audio and video share one clock (PLAN §3, §11).

The playback clock starts at the container start: t = pts - format.start_time.
Audio that starts late (e.g. 0.5 s after the video) keeps its delay, so a sound
at 24.1 s in the player is at 24.1 s in our arrays too.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from vms import ffmpeg_utils as ff
from vms.config import AppConfig


class MediaError(Exception):
    """A problem with the uploaded file. The message is safe to show to the user."""


@dataclass
class ProbeInfo:
    path: str
    size_bytes: int
    duration: float
    format_name: str
    video_codec: str | None
    audio_codec: str | None
    width: int | None
    height: int | None
    fps: float | None
    format_start: float
    video_start: float | None
    audio_start: float | None
    rotation: float = 0.0     # degrees from a "rotate" tag or a Display Matrix (phone videos); 0 = upright


def _rotation(video: dict | None) -> float:
    """Rotation of the video stream in degrees (0 if none). Phones store it as a tag or as side data."""
    if not video:
        return 0.0
    tag = _float_or_none(video.get("tags", {}).get("rotate"))
    if tag:
        return tag
    for side in video.get("side_data_list", []) or []:
        value = _float_or_none(side.get("rotation"))
        if value:
            return value
    return 0.0


def _float_or_none(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rate(text: str | None) -> float | None:
    """'30000/1001' -> 29.97; '0/0' or missing -> None."""
    if not text or "/" not in text:
        return _float_or_none(text)
    num, den = text.split("/")
    return float(num) / float(den) if float(den) else None


def probe(path: str) -> ProbeInfo:
    """Describe a media file using ffprobe (first video and first audio stream)."""
    try:
        data = ff.ffprobe_json(path)
    except RuntimeError as exc:
        raise MediaError("Please upload an MP4 file.") from exc
    fmt = data.get("format", {})
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    return ProbeInfo(
        path=path,
        size_bytes=os.path.getsize(path),
        duration=_float_or_none(fmt.get("duration")) or 0.0,
        format_name=fmt.get("format_name", ""),
        video_codec=video.get("codec_name") if video else None,
        audio_codec=audio.get("codec_name") if audio else None,
        width=video.get("width") if video else None,
        height=video.get("height") if video else None,
        fps=_rate(video.get("avg_frame_rate")) if video else None,
        format_start=_float_or_none(fmt.get("start_time")) or 0.0,
        video_start=_float_or_none(video.get("start_time")) if video else None,
        audio_start=_float_or_none(audio.get("start_time")) if audio else None,
        rotation=_rotation(video),
    )


def validate(info: ProbeInfo, cfg: AppConfig) -> None:
    """Raise MediaError with a user-facing message if the file is not accepted."""
    if not info.path.lower().endswith(".mp4") or "mp4" not in info.format_name:
        raise MediaError("Please upload an MP4 file.")
    if info.video_codec != "h264" or info.audio_codec != "aac":
        raise MediaError("Only MP4 files with H.264 video and AAC audio are supported.")
    if info.duration > cfg.max_duration_s + 1e-3:
        raise MediaError("Video is longer than 60 seconds.")
    if info.size_bytes > cfg.max_bytes:
        raise MediaError("File is larger than 100 MiB.")


def decode_audio(path: str, sr: int = 48000, duration: float | None = None) -> np.ndarray:
    """Mono float32 audio on the playback clock, padded/trimmed to the video duration."""
    audio = ff.decode_audio_mono(path, sr)
    if duration is None:
        return audio
    n = int(round(duration * sr))
    if len(audio) >= n:
        return audio[:n]
    return np.concatenate([audio, np.zeros(n - len(audio), dtype=np.float32)])


def _target_size(width: int, height: int, short_side: int) -> tuple[int, int]:
    """Scale so the shorter side is `short_side`, keep the aspect ratio, round to even numbers."""
    scale = short_side / min(width, height)
    w = max(2, int(round(width * scale / 2)) * 2)
    h = max(2, int(round(height * scale / 2)) * 2)
    return w, h


def decode_video_frames(path: str, short_side: int = 224) -> tuple[list[np.ndarray], np.ndarray]:
    """Decode every video frame (RGB uint8, shorter side = short_side) with its time in seconds.

    Times are on the playback clock: frame time minus the container start time.
    """
    import av  # imported here so the rest of the module works without PyAV

    frames, times = [], []
    with av.open(path) as container:
        start = container.start_time / 1e6 if container.start_time is not None else 0.0
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            t = frame.time
            if t is None:
                t = float(frame.pts * stream.time_base)
            w, h = _target_size(frame.width, frame.height, short_side)
            frames.append(frame.to_ndarray(format="rgb24", width=w, height=h))
            times.append(t - start)
    order = np.argsort(times, kind="stable")  # decode order may differ from time order
    return [frames[i] for i in order], np.asarray(times, dtype=np.float64)[order]


def frame_indices_for_window(pts: np.ndarray, center: float, window: float = 2.0,
                             n: int = 8) -> list[int]:
    """Indices of the n frames used for the video window centred on `center` (PLAN §3).

    Sample times are tau_i = center - window/2 + (i + 0.5) * window/n. For each
    we take the last frame whose time <= tau_i (the frame on screen at that
    moment); before the first frame we use frame 0. A tiny tolerance absorbs
    float rounding when tau_i equals a frame time exactly.
    """
    pts = np.asarray(pts, dtype=np.float64)
    taus = center - window / 2 + (np.arange(n) + 0.5) * (window / n)
    idx = np.searchsorted(pts, taus + 1e-9, side="right") - 1
    return np.clip(idx, 0, len(pts) - 1).astype(int).tolist()


def audio_window(audio: np.ndarray, sr: int, center: float, length: float = 1.0) -> np.ndarray:
    """The `length`-second piece of audio centred on `center`, zero-padded outside the audio."""
    n = int(round(length * sr))
    start = int(round((center - length / 2) * sr))
    out = np.zeros(n, dtype=np.float32)
    src0, src1 = max(0, start), min(len(audio), start + n)
    if src1 > src0:
        out[src0 - start:src1 - start] = audio[src0:src1]
    return out


def trim_to_audible(window: np.ndarray, sr: int, floor_db: float, frame: float = 0.01) -> np.ndarray:
    """Crop a window to its audible part (PLAN §4.5).

    CLAP scores digital silence oddly high, so a window that is mostly silence
    would be judged by its silence. We keep samples from the first to the end of
    the last 10-ms frame whose RMS is >= floor_db. No audible frame -> unchanged.
    """
    n = int(round(frame * sr))
    count = int(np.ceil(len(window) / n)) if len(window) else 0
    padded = np.zeros(count * n, dtype=np.float64)
    padded[:len(window)] = window
    db = 20 * np.log10(np.sqrt((padded.reshape(count, n) ** 2).mean(axis=1)) + 1e-10)
    loud = np.flatnonzero(db >= floor_db)
    if len(loud) == 0:
        return window
    return window[loud[0] * n:min(len(window), (loud[-1] + 1) * n)]


def window_motion(frames: list[np.ndarray]) -> float:
    """How much the picture changes inside a window (PLAN §4.5).

    Grayscale = mean of R, G, B. For each pair of consecutive frames take the mean
    absolute pixel difference (0-255), then average over the pairs. 0.0 for < 2 frames.
    """
    if len(frames) < 2:
        return 0.0
    gray = [np.asarray(f, dtype=np.float32).mean(axis=2) for f in frames]
    return float(np.mean([np.abs(b - a).mean() for a, b in zip(gray, gray[1:])]))


# ---------------------------------------------------------------------------
# T18: accept common video files by converting them to the format we analyse
# ---------------------------------------------------------------------------

NOTE_CONVERTED = "Converted to MP4 (H.264 + AAC) so it can be analysed."
NOTE_TRIMMED = "Trimmed to the first 60 seconds."
NOTE_ROTATED = "Rotated upright."
NOTE_SILENT = "This video had no sound, so a silent track was added — no sounds can be found in it."


def normalize_video(src: str, dst: str, cfg: AppConfig) -> list[str]:
    """Make `dst` an MP4 (H.264 + AAC, at most max_duration_s) from any common video file.

    A file that already fits (and is not rotated) is COPIED byte-for-byte, so sample
    clips behave exactly as before. Anything else is converted with ffmpeg; this also
    straightens rotated phone videos, which PyAV would otherwise decode sideways. Returns
    short notes for the user (empty list = nothing was changed). This is slow:
    the web server must call it in a worker thread.
    """
    import shutil

    try:
        info = probe(src)
    except MediaError as exc:
        raise MediaError("Could not read this file as a video.") from exc
    if info.video_codec is None:
        raise MediaError("This file has no video.")

    fits = (src.lower().endswith(".mp4") and "mp4" in info.format_name
            and info.video_codec == "h264" and info.audio_codec == "aac"
            and info.duration <= cfg.max_duration_s + 1e-3 and info.rotation == 0)
    if fits:
        shutil.copyfile(src, dst)
        notes: list[str] = []
    else:
        notes = [NOTE_CONVERTED]
        has_audio = info.audio_codec is not None
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", src]
        if not has_audio:  # a silent track, so every clip has audio (the app expects it)
            cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono"]
        # A small margin below the limit, so the result surely passes validate().
        cmd += ["-t", str(cfg.max_duration_s - 0.05),
                "-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                # Width at most 1280 and always even (H.264 needs even sizes; e.g. 853x480 inputs).
                "-vf", "scale='min(1280,trunc(iw/2)*2)':-2", "-r", "30",
                "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "1"]
        if not has_audio:  # stop the endless silent track at the end of the video;
            cmd += ["-shortest"]  # never with real audio: a short audio track must not cut the video
        cmd += ["-movflags", "+faststart", dst + ".tmp.mp4"]
        try:
            ff.run(cmd)
            os.replace(dst + ".tmp.mp4", dst)
        except RuntimeError as exc:
            raise MediaError("Could not convert this video: it may be damaged or use an unusual format.") from exc
        finally:
            if os.path.exists(dst + ".tmp.mp4"):
                os.remove(dst + ".tmp.mp4")
        if info.duration > cfg.max_duration_s + 1e-3:
            notes.append(NOTE_TRIMMED)
        if info.rotation != 0:
            notes.append(NOTE_ROTATED)
        if not has_audio:
            notes.append(NOTE_SILENT)

    try:
        validate(probe(dst), cfg)
    except MediaError:
        os.remove(dst)                         # never leave an unusable file behind
        raise
    return notes
