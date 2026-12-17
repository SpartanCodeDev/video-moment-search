"""T18: converting uploaded videos (real ffmpeg/ffprobe; skipped when they are missing)."""
import hashlib
import os
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from tests.test_api import FakeIndexer
from vms import media
from vms.config import load_config

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "config.yaml")
pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg/ffprobe not installed")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def lavfi_video(size="160x96", rate=30, duration=2):
    return ["-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}:duration={duration}"]


def lavfi_sine(duration=2):
    return ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}:sample_rate=48000"]


H264_AAC = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "1"]


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG, None)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Small test files, made once."""
    d = tmp_path_factory.mktemp("videos")
    f = {name: str(d / name) for name in ("ok.mp4", "clip.avi", "silent.mp4", "long.mp4", "odd.mkv",
                                          "plain.mp4", "rotated.mp4", "audio.m4a")}
    ffmpeg(*lavfi_video(), *lavfi_sine(), *H264_AAC, "-shortest", f["ok.mp4"])
    ffmpeg(*lavfi_video(), *lavfi_sine(), "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-shortest", f["clip.avi"])
    ffmpeg(*lavfi_video(), "-c:v", "libx264", "-pix_fmt", "yuv420p", f["silent.mp4"])
    ffmpeg(*lavfi_video("64x64", 5, 61), *lavfi_sine(61), *H264_AAC, "-shortest", f["long.mp4"])
    ffmpeg(*lavfi_video("853x480", 10, 1), *lavfi_sine(1), "-c:v", "ffv1", "-c:a", "pcm_s16le", "-shortest", f["odd.mkv"])
    ffmpeg(*lavfi_video(), *lavfi_sine(), *H264_AAC, "-shortest", f["plain.mp4"])
    ffmpeg("-display_rotation", "90", "-i", f["plain.mp4"], "-c", "copy", f["rotated.mp4"])
    ffmpeg(*lavfi_sine(), "-c:a", "aac", f["audio.m4a"])
    return f


def size_of(path):
    v = [s for s in media.ff.ffprobe_json(path)["streams"] if s["codec_type"] == "video"][0]
    return v["width"], v["height"]


def test_compliant_mp4_copied_unchanged(files, cfg, tmp_path):
    dst = str(tmp_path / "out.mp4")
    assert media.normalize_video(files["ok.mp4"], dst, cfg) == []
    assert open(dst, "rb").read() == open(files["ok.mp4"], "rb").read()


def test_avi_is_converted(files, cfg, tmp_path):
    dst = str(tmp_path / "out.mp4")
    notes = media.normalize_video(files["clip.avi"], dst, cfg)
    assert notes == [media.NOTE_CONVERTED]
    info = media.probe(dst)
    assert (info.video_codec, info.audio_codec) == ("h264", "aac")
    media.validate(info, cfg)


def test_no_audio_gets_silent_track(files, cfg, tmp_path):
    dst = str(tmp_path / "out.mp4")
    notes = media.normalize_video(files["silent.mp4"], dst, cfg)
    assert media.NOTE_SILENT in notes and media.NOTE_CONVERTED in notes
    info = media.probe(dst)
    assert info.audio_codec == "aac" and info.duration == pytest.approx(2.0, abs=0.1)
    assert abs(media.decode_audio(dst)).max() < 1e-3


def test_long_clip_is_trimmed(files, cfg, tmp_path):
    dst = str(tmp_path / "out.mp4")
    notes = media.normalize_video(files["long.mp4"], dst, cfg)
    assert media.NOTE_TRIMMED in notes
    info = media.probe(dst)
    assert info.duration < cfg.max_duration_s     # 59.95-s cut; the last 30-fps frame may end at 59.967
    media.validate(info, cfg)


def test_short_audio_does_not_cut_the_video(cfg, tmp_path):
    """A 3-s video whose audio track lasts only 1 s keeps all 3 s after conversion."""
    src = str(tmp_path / "short_audio.mkv")
    ffmpeg(*lavfi_video(duration=3), *lavfi_sine(1), "-c:v", "mpeg4", "-c:a", "pcm_s16le", src)
    dst = str(tmp_path / "out.mp4")
    media.normalize_video(src, dst, cfg)
    assert media.probe(dst).duration == pytest.approx(3.0, abs=0.15)


def test_odd_width_becomes_even(files, cfg, tmp_path):
    dst = str(tmp_path / "out.mp4")
    media.normalize_video(files["odd.mkv"], dst, cfg)
    width, height = size_of(dst)
    assert width % 2 == 0 and height % 2 == 0 and width == 852


def test_rotated_mp4_is_converted_upright(files, cfg, tmp_path):
    assert media.probe(files["rotated.mp4"]).rotation != 0
    dst = str(tmp_path / "out.mp4")
    notes = media.normalize_video(files["rotated.mp4"], dst, cfg)
    assert media.NOTE_ROTATED in notes and media.NOTE_CONVERTED in notes
    assert media.probe(dst).rotation == 0
    assert size_of(dst) == (96, 160)                       # 160x96 turned upright


def test_audio_only_has_no_video(files, cfg, tmp_path):
    with pytest.raises(media.MediaError, match="This file has no video."):
        media.normalize_video(files["audio.m4a"], str(tmp_path / "out.mp4"), cfg)
    assert not os.path.exists(tmp_path / "out.mp4")


def test_unreadable_file(cfg, tmp_path):
    bad = tmp_path / "x.mov"
    bad.write_bytes(b"definitely not a video")
    with pytest.raises(media.MediaError, match="Could not read this file as a video."):
        media.normalize_video(str(bad), str(tmp_path / "out.mp4"), cfg)


# --- the upload API with real conversion ---------------------------------------

def client_for(cfg, tmp_path):
    app = create_app(cfg, FakeIndexer(), str(tmp_path / "uploads"), warm_up=False, calibrated_only=False)
    return TestClient(app), app


def post(client, path, name):
    with open(path, "rb") as f:
        return client.post("/api/videos", files={"file": (name, f.read(), "application/octet-stream")})


@pytest.mark.parametrize("name", ["clip.avi", "phone.mov"])
def test_upload_any_name_is_converted_in_the_job(files, cfg, tmp_path, name):
    client, app = client_for(cfg, tmp_path)
    r = post(client, files["clip.avi"], name)
    assert r.status_code == 200 and set(r.json()) == {"video_id", "state"}
    vid = r.json()["video_id"]
    st = app.state.jobs.wait(vid, timeout=60)
    assert st["state"] == "ready" and st["converted"] is True and st["notes"] == [media.NOTE_CONVERTED]
    f = client.get(f"/api/videos/{vid}/file")
    assert f.status_code == 200 and f.headers["content-type"] == "video/mp4"
    assert os.listdir(tmp_path / "uploads") == [f"{vid}.mp4"]           # the original was removed
    assert (media.probe(str(tmp_path / "uploads" / f"{vid}.mp4")).video_codec) == "h264"


def test_compliant_upload_keeps_its_id(files, cfg, tmp_path):
    client, app = client_for(cfg, tmp_path)
    data = open(files["ok.mp4"], "rb").read()
    r = client.post("/api/videos", files={"file": ("ok.mp4", data, "video/mp4")})
    vid = r.json()["video_id"]
    assert vid == hashlib.sha256(data).hexdigest()[:16]
    st = app.state.jobs.wait(vid, timeout=60)
    assert st["converted"] is False and st["notes"] == []
    assert open(tmp_path / "uploads" / f"{vid}.mp4", "rb").read() == data


def test_non_video_upload_is_400(files, cfg, tmp_path):
    client, _ = client_for(cfg, tmp_path)
    for path, name in ((files["audio.m4a"], "song.m4a"), (None, "notes.txt")):
        content = open(path, "rb").read() if path else b"just text"
        r = client.post("/api/videos", files={"file": (name, content, "application/octet-stream")})
        assert r.status_code == 400 and r.json() == {"error": "This file has no video."}
    assert os.listdir(tmp_path / "uploads") == []


def test_file_route_unknown_ids(cfg, tmp_path):
    client, _ = client_for(cfg, tmp_path)
    assert client.get("/api/videos/0123456789abcdef/file").status_code == 404
    assert client.get("/api/videos/not-an-id/file").status_code == 404
    assert client.get("/api/videos/..%2F..%2Fsecret/file").status_code != 200
