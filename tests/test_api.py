"""Tests for the FastAPI app (no models, no GPU, no real video decoding)."""
import os
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from vms import media
from vms.config import load_config, with_overrides
from vms.events import grid_times
from vms.types import Event, VideoIndex

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "config.yaml")
QUERY = "Find the dog bark while the door closes"


class FakeIndexer:
    """Returns an index with supplied events (bark + door closings). Can be paused with `gate`."""

    def __init__(self, bark=(24.1, 24.6), fail=None):
        self.bark, self.fail = bark, fail
        self.cache = {}
        self.loaded = False
        self.device = "cpu"
        self.gate = threading.Event()
        self.gate.set()
        self.calls = 0

    @property
    def models_loaded(self):
        return self.loaded

    def load_models(self):
        self.loaded = True

    def load_cached(self, video_id):
        return self.cache.get(video_id)

    def index_video(self, path, video_id=None, progress=None, use_cache=True):
        self.calls += 1
        self.gate.wait(5)
        if progress:
            progress(0.5, "clap")
        if self.fail:
            raise self.fail
        doors = [Event("gt-door-0", "door_closing", 7.8, 9.367, 1.0),
                 Event("gt-door-1", "door_closing", 23.8, 25.367, 1.0)]
        index = VideoIndex(video_id=video_id, duration=30.0, step=0.25, grid=grid_times(30.0, 0.25).tolist(),
                           raw_scores={}, supplied_events={
                               "dog_bark": [Event("gt-snd-0", "dog_bark", *self.bark, 1.0)],
                               "door_closing": doors})
        self.cache[video_id] = index
        return index


@pytest.fixture
def cfg():
    return load_config(CONFIG, None)


@pytest.fixture(autouse=True)
def fake_probe(monkeypatch):
    """Every uploaded byte string 'is' a valid 30-s H.264/AAC MP4."""
    def probe(path):
        return media.ProbeInfo(path=path, size_bytes=os.path.getsize(path), duration=30.0,
                               format_name="mov,mp4,m4a,3gp,3g2,mj2", video_codec="h264", audio_codec="aac",
                               width=480, height=480, fps=30.0, format_start=0.0, video_start=0.0, audio_start=0.0)
    monkeypatch.setattr(media, "probe", probe)


def make_client(cfg, tmp_path, indexer=None, samples_dir=None):
    indexer = indexer or FakeIndexer()
    app = create_app(cfg, indexer, str(tmp_path / "uploads"), samples_dir=samples_dir, warm_up=False)
    return TestClient(app), app, indexer


def upload(client, content=b"fake mp4 bytes", name="clip.mp4"):
    return client.post("/api/videos", files={"file": (name, content, "video/mp4")})


def wait_ready(app, video_id):
    return app.state.jobs.wait(video_id, timeout=5)


def test_health(cfg, tmp_path):
    client, _, _ = make_client(cfg, tmp_path)
    assert client.get("/api/health").json() == {"status": "ok", "device": "cpu", "models_loaded": False}


def test_warm_up_loads_models(cfg, tmp_path):
    indexer = FakeIndexer()
    app = create_app(cfg, indexer, str(tmp_path / "u"), warm_up=True)
    with TestClient(app) as client:
        for _ in range(50):
            if client.get("/api/health").json()["models_loaded"]:
                break
            time.sleep(0.02)
        assert client.get("/api/health").json()["models_loaded"] is True


def test_vocabulary(cfg, tmp_path):
    client, _, _ = make_client(cfg, tmp_path)
    v = client.get("/api/vocabulary").json()
    assert [s["label"] for s in v["sounds"]] == ["dog_bark", "gunshot", "handclap", "bell"]
    assert [a["label"] for a in v["actions"]] == ["door_closing", "person_sitting_down", "person_waving"]
    assert v["sounds"][0] == {"label": "dog_bark", "display": "dog bark", "calibrated": False}
    assert v["connectors"] == ["while", "when"] and v["example_query"] == cfg.example_query


def test_upload_index_and_search(cfg, tmp_path):
    client, app, _ = make_client(cfg, tmp_path)
    r = upload(client)
    assert r.status_code == 200
    body = r.json()
    assert len(body["video_id"]) == 16 and body["state"] in ("queued", "processing", "ready")
    assert wait_ready(app, body["video_id"])["state"] == "ready"
    st = client.get(f"/api/videos/{body['video_id']}/status").json()
    assert st == {"video_id": body["video_id"], "state": "ready", "progress": 1.0, "stage": "done", "error": None}
    res = client.post(f"/api/videos/{body['video_id']}/search", json={"query": QUERY}).json()
    assert res["supported"] and res["method"] == "overlap" and len(res["results"]) == 1
    hit = res["results"][0]
    assert (hit["sound"]["start"], hit["sound"]["end"]) == (24.1, 24.6)
    assert hit["overlap"] == pytest.approx(0.5)
    # Only the final file is kept in the upload folder.
    assert sorted(os.listdir(tmp_path / "uploads")) == [f"{body['video_id']}.mp4"]


def test_same_file_reuses_index(cfg, tmp_path):
    client, app, indexer = make_client(cfg, tmp_path)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    again = upload(client).json()
    assert again == {"video_id": vid, "state": "ready"} and indexer.calls == 1
    assert sorted(os.listdir(tmp_path / "uploads")) == [f"{vid}.mp4"]


def test_moved_bark_no_match(cfg, tmp_path):
    client, app, _ = make_client(cfg, tmp_path, FakeIndexer(bark=(27.1, 27.6)))
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    res = client.post(f"/api/videos/{vid}/search", json={"query": QUERY, "method": "overlap"}).json()
    assert res["results"] == [] and res["message"] == "No match found."


def test_unsupported_query(cfg, tmp_path):
    client, app, _ = make_client(cfg, tmp_path)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    res = client.post(f"/api/videos/{vid}/search", json={"query": "find the cat"}).json()
    assert res["supported"] is False and res["example"] == cfg.example_query
    assert set(res["vocabulary"]) == {"sounds", "actions"}


def test_bad_search_body(cfg, tmp_path):
    client, app, _ = make_client(cfg, tmp_path)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    r = client.post(f"/api/videos/{vid}/search", json={"query": QUERY, "method": "magic"})
    assert r.status_code == 422 and "error" in r.json()


def test_search_before_ready_is_409(cfg, tmp_path):
    indexer = FakeIndexer()
    indexer.gate.clear()                                  # hold the worker
    client, app, _ = make_client(cfg, tmp_path, indexer)
    vid = upload(client).json()["video_id"]
    assert client.get(f"/api/videos/{vid}/status").json()["state"] in ("queued", "processing")
    r = client.post(f"/api/videos/{vid}/search", json={"query": QUERY})
    assert r.status_code == 409 and r.json() == {"error": "Video is still being analysed."}
    indexer.gate.set()
    assert wait_ready(app, vid)["state"] == "ready"


def test_indexing_errors_reported(cfg, tmp_path):
    client, app, _ = make_client(cfg, tmp_path, FakeIndexer(fail=RuntimeError("CUDA out of memory")))
    vid = upload(client).json()["video_id"]
    st = wait_ready(app, vid)
    assert st["state"] == "error" and st["error"] == "Analysis failed: CUDA out of memory"
    client2, app2, _ = make_client(cfg, tmp_path / "b",
                                   FakeIndexer(fail=media.MediaError("Video is longer than 60 seconds.")))
    vid2 = upload(client2).json()["video_id"]
    assert wait_ready(app2, vid2)["error"] == "Video is longer than 60 seconds."


def test_unknown_id_404(cfg, tmp_path):
    client, _, _ = make_client(cfg, tmp_path)
    r = client.get("/api/videos/0123456789abcdef/status")
    assert r.status_code == 404 and "error" in r.json()
    r = client.post("/api/videos/0123456789abcdef/search", json={"query": QUERY})
    assert r.status_code == 404 and "error" in r.json()


def test_too_large_is_413_and_cleaned_up(cfg, tmp_path):
    client, _, indexer = make_client(with_overrides(cfg, max_bytes=10), tmp_path)
    r = upload(client, content=b"x" * (3 * 1024 * 1024))
    assert r.status_code == 413 and r.json() == {"error": "File is larger than 100 MiB."}
    assert os.listdir(tmp_path / "uploads") == [] and indexer.calls == 0


def test_wrong_extension_is_400(cfg, tmp_path):
    client, _, _ = make_client(cfg, tmp_path)
    r = upload(client, name="clip.mkv")
    assert r.status_code == 400 and r.json() == {"error": "Please upload an MP4 file."}
    assert not os.path.exists(tmp_path / "uploads") or os.listdir(tmp_path / "uploads") == []


def test_invalid_media_is_400_and_cleaned_up(cfg, tmp_path, monkeypatch):
    def bad_validate(info, c):
        raise media.MediaError("Only MP4 files with H.264 video and AAC audio are supported.")
    monkeypatch.setattr(media, "validate", bad_validate)
    client, _, _ = make_client(cfg, tmp_path)
    r = upload(client)
    assert r.status_code == 400 and r.json()["error"].startswith("Only MP4 files")
    assert os.listdir(tmp_path / "uploads") == []


def test_samples(cfg, tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "a.mp4").write_bytes(b"aaa")
    (samples / "b.txt").write_text("not a video")
    (samples / "test_z.mp4").write_bytes(b"zz")
    (tmp_path / "secret.mp4").write_bytes(b"secret")
    client, _, _ = make_client(cfg, tmp_path, samples_dir=str(samples))
    assert client.get("/api/samples").json() == {"samples": [{"name": "test_z.mp4", "size": 2},
                                                             {"name": "a.mp4", "size": 3}]}
    r = client.get("/api/samples/a.mp4")
    assert r.status_code == 200 and r.content == b"aaa" and r.headers["content-type"] == "video/mp4"
    assert client.get("/api/samples/b.txt").status_code == 404
    assert client.get("/api/samples/missing.mp4").status_code == 404
    assert client.get("/api/samples/..%2Fsecret.mp4").status_code == 404
    assert client.get("/api/samples/../secret.mp4").status_code == 404
    assert client.get("/api/samples/..secret.mp4").status_code == 404


def test_no_samples_dir(cfg, tmp_path):
    client, _, _ = make_client(cfg, tmp_path)
    assert client.get("/api/samples").json() == {"samples": []}
    assert client.get("/api/samples/a.mp4").status_code == 404


def test_static_page(cfg, tmp_path):
    client, _, _ = make_client(cfg, tmp_path)
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "Video Moment Search" in r.text
    assert client.get("/app.js").status_code == 200 and client.get("/style.css").status_code == 200
    # API routes still win over the static mount.
    assert client.get("/api/health").status_code == 200
