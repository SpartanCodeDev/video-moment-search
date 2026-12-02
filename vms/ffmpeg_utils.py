"""Small helpers around the ffmpeg / ffprobe command-line tools.

Every command is passed as a list of arguments (never one shell string), so file
names with spaces or odd characters can never break the command.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf


def require_tools() -> None:
    """Raise RuntimeError if ffmpeg or ffprobe is not installed."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"ffmpeg/ffprobe not found ({', '.join(missing)} missing). "
            "Install ffmpeg (on Colab it is preinstalled)."
        )


def run(cmd: list[str], input_bytes: bytes | None = None) -> bytes:
    """Run a command and return its stdout.

    On a non-zero exit code we raise RuntimeError with the command and the end of
    stderr, because ffmpeg puts the useful error message at the end.
    """
    proc = subprocess.run(cmd, input=input_bytes, check=False, capture_output=True)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{stderr}")
    return proc.stdout


def ffprobe_json(path: str) -> dict:
    """Return ffprobe's description of a media file (format + streams) as a dict."""
    out = run(["ffprobe", "-v", "error", "-print_format", "json",
               "-show_format", "-show_streams", path])
    return json.loads(out)


def decode_audio_mono(path: str, sr: int = 48000) -> np.ndarray:
    """Decode the first audio stream to a float32 mono array at `sr` Hz.

    `aresample=...:async=1:first_pts=0` pads/trims the start so that sample 0 is
    time 0.0 on the playback clock (PLAN §3).
    """
    out = run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0",
               "-af", f"aresample={sr}:async=1:first_pts=0",
               "-ac", "1", "-f", "f32le", "-"])
    return np.frombuffer(out, dtype=np.float32).copy()


def decode_video_rgb(path: str, fps: int = 30, size: int = 480) -> np.ndarray:
    """Decode a video to (N, size, size, 3) uint8 RGB frames at a fixed frame rate.

    Non-square video is scaled down to fit and letter-boxed (black bars).
    """
    vf = (f"fps={fps},scale={size}:{size}:force_original_aspect_ratio=decrease,"
          f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2")
    out = run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-vf", vf,
               "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
    frames = np.frombuffer(out, dtype=np.uint8)
    return frames.reshape(-1, size, size, 3).copy()


def _write_temp_wav(audio: np.ndarray, sr: int) -> str:
    """Save audio to a temporary 16-bit WAV file and return its path."""
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(path, np.asarray(audio, dtype=np.float32), sr, subtype="PCM_16")
    return path

def _run_to_file(cmd: list[str], out_path: str, input_bytes: bytes | None = None) -> None:
    """Run an ffmpeg command whose LAST argument is the output file.

    ffmpeg writes to `out_path + ".tmp.mp4"` first and we rename it only on
    success, so a crash never leaves a half-written file that looks finished.
    """
    tmp_path = out_path + ".tmp.mp4"
    try:
        run(cmd[:-1] + [tmp_path], input_bytes=input_bytes)
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def encode_video_with_audio(frames: np.ndarray, fps: int, audio: np.ndarray,
                            sr: int, out_path: str) -> None:
    """Encode RGB frames + mono audio into an H.264/AAC MP4.

    The frames go in through stdin; the audio through a temporary WAV file.
    `-t` fixes the duration to exactly len(frames)/fps (we do not use -shortest,
    which can cut the file at the end of the shorter stream).
    """
    n, height, width, _ = frames.shape
    wav_path = _write_temp_wav(audio, sr)
    try:
        cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "-",
               "-i", wav_path,
               "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-r", str(fps),
               "-c:a", "aac", "-b:a", "128k", "-ar", str(sr), "-ac", "1",
               "-t", str(n / fps), "-movflags", "+faststart", out_path]
        _run_to_file(cmd, out_path,
                     input_bytes=np.ascontiguousarray(frames, dtype=np.uint8).tobytes())
    finally:
        os.remove(wav_path)


def mux_audio(video_path: str, audio: np.ndarray, sr: int, out_path: str) -> None:
    """Copy the video stream of `video_path` and replace its audio with `audio`.

    The video is not re-encoded (-c:v copy), so every clip shares identical frames.
    """
    wav_path = _write_temp_wav(audio, sr)
    try:
        _run_to_file(["ffmpeg", "-v", "error", "-y", "-i", video_path, "-i", wav_path,
                      "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                      "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "1",
                      "-movflags", "+faststart", out_path], out_path)
    finally:
        os.remove(wav_path)
