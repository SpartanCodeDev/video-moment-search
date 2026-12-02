"""Tests for vms/media.py. The real-file tests need ffmpeg and PyAV and are skipped without them."""
import dataclasses
import importlib.util
import os
import shutil
import subprocess

import numpy as np
import pytest

from vms import media
from vms.config import load_config

SR = 48000
CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "config.yaml")
needs_tools = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None or importlib.util.find_spec("av") is None,
    reason="ffmpeg/ffprobe or PyAV missing")


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG, None)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """3-s test pattern at 30 fps + a 440 Hz tone that starts 0.5 s late."""
    out = str(tmp_path_factory.mktemp("media") / "clip.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc=size=128x128:rate=30:duration=3",
                    "-itsoffset", "0.5", "-f", "lavfi", "-i", "sine=frequency=440:duration=2.5:sample_rate=48000",
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "48000", "-ac", "1", out], check=True)
    return out


@needs_tools
def test_probe_and_validate(clip, cfg):
    info = media.probe(clip)
    assert (info.video_codec, info.audio_codec) == ("h264", "aac")
    assert info.duration == pytest.approx(3.0, abs=0.1)
    assert (info.width, info.height) == (128, 128) and info.fps == pytest.approx(30.0)
    media.validate(info, cfg)


@needs_tools
def test_validate_rejects_mkv(clip, cfg, tmp_path):
    mkv = str(tmp_path / "clip.mkv")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-c", "copy", mkv], check=True)
    with pytest.raises(media.MediaError, match="Please upload an MP4 file."):
        media.validate(media.probe(mkv), cfg)


def _info(**changes):
    base = media.ProbeInfo(path="x.mp4", size_bytes=1000, duration=30.0, format_name="mov,mp4,m4a,3gp,3g2,mj2",
                           video_codec="h264", audio_codec="aac", width=480, height=480, fps=30.0,
                           format_start=0.0, video_start=0.0, audio_start=0.0)
    return dataclasses.replace(base, **changes)


@pytest.mark.parametrize("changes, message", [
    ({"path": "x.mov"}, "Please upload an MP4 file."),
    ({"format_name": "matroska,webm"}, "Please upload an MP4 file."),
    ({"audio_codec": "mp3"}, "Only MP4 files with H.264 video and AAC audio are supported."),
    ({"audio_codec": None}, "Only MP4 files with H.264 video and AAC audio are supported."),
    ({"video_codec": "hevc"}, "Only MP4 files with H.264 video and AAC audio are supported."),
    ({"duration": 61.0}, "Video is longer than 60 seconds."),
    ({"size_bytes": 104857601}, "File is larger than 100 MiB."),
])
def test_validate_messages(cfg, changes, message):
    with pytest.raises(media.MediaError) as exc:
        media.validate(_info(**changes), cfg)
    assert str(exc.value) == message


def test_validate_accepts_limits(cfg):
    media.validate(_info(duration=60.0005, size_bytes=104857600), cfg)


@needs_tools
def test_decode_audio_keeps_delayed_start(clip):
    audio = media.decode_audio(clip, SR, duration=3.0)
    assert len(audio) == 3 * SR
    first_loud = np.flatnonzero(np.abs(audio) > 0.1)[0] / SR
    assert first_loud == pytest.approx(0.5, abs=0.03)


@needs_tools
def test_decode_video_frames(clip):
    frames, pts = media.decode_video_frames(clip)
    assert 88 <= len(frames) <= 92 and len(frames) == len(pts)
    assert np.all(np.diff(pts) > 0) and pts[0] == pytest.approx(0.0, abs=0.02)
    assert frames[0].shape == (224, 224, 3) and frames[0].dtype == np.uint8


def test_target_size_keeps_aspect():
    assert media._target_size(1920, 1080, 224) == (398, 224)
    assert media._target_size(1080, 1920, 224) == (224, 398)


def test_frame_indices_for_window():
    pts = np.arange(30) / 10.0                       # 10 fps, 0.0 .. 2.9 s
    # tau = 0.125, 0.375, ..., 1.875 -> last frame at or before each
    assert media.frame_indices_for_window(pts, 1.0) == [1, 3, 6, 8, 11, 13, 16, 18]
    # start: tau < 0 -> frame 0
    assert media.frame_indices_for_window(pts, 0.0) == [0, 0, 0, 0, 1, 3, 6, 8]
    # end: never past the last frame
    assert media.frame_indices_for_window(pts, 3.0) == [21, 23, 26, 28, 29, 29, 29, 29]
    # a tau exactly on a frame time picks that frame
    assert media.frame_indices_for_window(np.array([0.0, 0.125, 0.25]), 1.0, 2.0, 8)[0] == 1


def test_audio_window_zero_padding():
    audio = np.ones(SR, dtype=np.float32)             # 1 s of ones
    w = media.audio_window(audio, SR, 0.0)            # [-0.5, 0.5)
    assert len(w) == SR and w[:SR // 2].sum() == 0 and np.all(w[SR // 2:] == 1)
    w = media.audio_window(audio, SR, 1.0)            # [0.5, 1.5)
    assert np.all(w[:SR // 2] == 1) and w[SR // 2:].sum() == 0
    w = media.audio_window(audio, SR, 5.0)            # completely outside
    assert w.sum() == 0


# --- T07: silence trimming and motion -------------------------------------------

def test_trim_to_audible_burst():
    w = np.zeros(SR, dtype=np.float32)
    w[int(0.3 * SR):int(0.5 * SR)] = 0.5
    out = media.trim_to_audible(w, SR, -50.0)
    assert len(out) / SR == pytest.approx(0.2, abs=0.01)
    assert out[0] == 0.5 and np.all(out == 0.5)


def test_trim_to_audible_all_silent_unchanged():
    w = np.zeros(SR, dtype=np.float32)
    assert media.trim_to_audible(w, SR, -50.0) is w


def test_window_motion():
    still = [np.full((32, 32, 3), 100, np.uint8)] * 8
    assert media.window_motion(still) == 0.0
    assert media.window_motion(still[:1]) == 0.0
    moving = []
    for i in range(8):
        f = np.zeros((32, 32, 3), np.uint8)
        f[10:18, 2 * i:2 * i + 8] = 255
        moving.append(f)
    assert media.window_motion(moving) > 0
