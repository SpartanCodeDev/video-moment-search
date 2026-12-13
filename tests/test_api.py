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


def make_client(cfg, tmp_path, indexer=None, samples_dir=None, calibrated_only=False):
    # The tests' config has no calibration.json, so the demo guard (T09) is off unless a test turns it on.
    indexer = indexer or FakeIndexer()
    app = create_app(cfg, indexer, str(tmp_path / "uploads"), samples_dir=samples_dir, warm_up=False,
                     calibrated_only=calibrated_only)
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
    assert st == {"video_id": body["video_id"], "state": "ready", "progress": 1.0, "stage": "done", "error": None,
                  "notes": [], "converted": False}                          # T18: uploads report conversion notes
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


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg not installed")
def test_non_mp4_name_accepted_then_conversion_error(cfg, tmp_path):
    """T18: any file name is accepted; bytes ffmpeg cannot convert end as a job error, files cleaned up."""
    client, app, _ = make_client(cfg, tmp_path)
    r = upload(client, name="clip.mkv")
    assert r.status_code == 200
    st = wait_ready(app, r.json()["video_id"])
    assert st["state"] == "error" and st["error"].startswith("Could not convert this video")
    assert os.listdir(tmp_path / "uploads") == []


def test_invalid_media_is_job_error_and_cleaned_up(cfg, tmp_path, monkeypatch):
    def bad_validate(info, c):
        raise media.MediaError("Only MP4 files with H.264 video and AAC audio are supported.")
    monkeypatch.setattr(media, "validate", bad_validate)
    client, app, _ = make_client(cfg, tmp_path)
    r = upload(client)
    assert r.status_code == 200                                   # T18: checks run in the job now
    st = wait_ready(app, r.json()["video_id"])
    assert st["state"] == "error" and st["error"].startswith("Only MP4 files")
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


# --- T09: demo-day fixes ------------------------------------------------------------

import json  # noqa: E402

from app import server as server_mod  # noqa: E402

CAL = os.path.join(os.path.dirname(CONFIG), "calibration.json")
WAVE_QUERY = "Find the gunshot while someone waves"


class WavingIndexer(FakeIndexer):
    """Gunshot during a 'waving' event: the false match seen live on the demo clip."""

    def index_video(self, path, video_id=None, progress=None, use_cache=True):
        index = super().index_video(path, video_id, progress, use_cache)
        index.supplied_events = {"gunshot": [Event("gt-snd-0", "gunshot", 24.1, 24.4, 1.0)],
                                 "person_waving": [Event("person_waving-000", "person_waving", 20.88, 26.88, 0.9)],
                                 "door_closing": index.supplied_events["door_closing"]}
        return index


@pytest.fixture
def cal_cfg():
    """The frozen calibration from the repo (gunshot, dog_bark, door_closing calibrated)."""
    if not os.path.exists(CAL):
        pytest.skip("configs/calibration.json not committed")
    return load_config(CONFIG, CAL)


def test_uncalibrated_action_refused_when_on(cal_cfg, tmp_path):
    client, app, _ = make_client(cal_cfg, tmp_path, WavingIndexer(), calibrated_only=True)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    res = client.post(f"/api/videos/{vid}/search", json={"query": WAVE_QUERY}).json()
    assert res == {"supported": False,
                   "message": "'person waving' is not calibrated yet, so results would be unreliable. "
                              "Calibrated: gunshot, dog bark, door closing.",
                   "example": cal_cfg.example_query,
                   "vocabulary": {"sounds": ["dog bark", "gunshot", "handclap", "bell"],
                                  "actions": ["door closing", "person sitting down", "person waving"]}}


def test_uncalibrated_sound_refused_when_on(cal_cfg, tmp_path):
    client, app, _ = make_client(cal_cfg, tmp_path, WavingIndexer(), calibrated_only=True)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    res = client.post(f"/api/videos/{vid}/search", json={"query": "find the bell while the door closes"}).json()
    assert res["supported"] is False and res["message"].startswith("'bell' is not calibrated yet")


def test_uncalibrated_allowed_when_off(cal_cfg, tmp_path):
    client, app, _ = make_client(cal_cfg, tmp_path, WavingIndexer(), calibrated_only=False)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    res = client.post(f"/api/videos/{vid}/search", json={"query": WAVE_QUERY}).json()
    assert res["supported"] is True and len(res["results"]) == 1
    assert res["results"][0]["action"]["label"] == "person_waving"


def test_calibrated_query_unchanged_by_guard(cal_cfg, tmp_path):
    results = []
    for flag in (True, False):
        client, app, _ = make_client(cal_cfg, tmp_path / str(flag), WavingIndexer(), calibrated_only=flag)
        vid = upload(client).json()["video_id"]
        wait_ready(app, vid)
        results.append(client.post(f"/api/videos/{vid}/search",
                                   json={"query": "Find the gunshot sound while the door closes"}).json())
    assert results[0] == results[1] and len(results[0]["results"]) == 1


def test_unsupported_shape_still_passes_through(cal_cfg, tmp_path):
    client, app, _ = make_client(cal_cfg, tmp_path, calibrated_only=True)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    res = client.post(f"/api/videos/{vid}/search", json={"query": "find the cat"}).json()
    assert res["supported"] is False and res["message"].startswith("Sorry")


@pytest.mark.parametrize("value, expected", [(None, True), ("1", True), ("0", False), ("false", False)])
def test_env_flag(monkeypatch, tmp_path, value, expected):
    seen = {}
    monkeypatch.setattr(server_mod, "create_app", lambda *a, **k: seen.update(k) or "app")
    monkeypatch.setenv("VMS_ROOT", os.path.dirname(os.path.dirname(CONFIG)))
    monkeypatch.setenv("VMS_UPLOAD_DIR", str(tmp_path))
    if value is None:
        monkeypatch.delenv("VMS_DEMO_CALIBRATED_ONLY", raising=False)
    else:
        monkeypatch.setenv("VMS_DEMO_CALIBRATED_ONLY", value)
    server_mod.create_app_from_env()
    assert seen["calibrated_only"] is expected


def test_index_sample_without_upload(cfg, tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "test_a.mp4").write_bytes(b"sample bytes")
    client, app, indexer = make_client(cfg, tmp_path, samples_dir=str(samples))
    r = client.post("/api/samples/test_a.mp4/index")
    assert r.status_code == 200
    vid = r.json()["video_id"]
    assert r.json()["state"] in ("queued", "processing", "ready")
    assert wait_ready(app, vid)["state"] == "ready"
    assert not (tmp_path / "uploads").exists()                     # nothing copied into the upload folder
    assert client.post("/api/samples/test_a.mp4/index").json() == {"video_id": vid, "state": "ready"}
    assert indexer.calls == 1
    # Uploading the same bytes gives the same id (and reuses the index).
    assert upload(client, content=b"sample bytes").json() == {"video_id": vid, "state": "ready"}


def test_index_sample_bad_names(cfg, tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    (samples / "notes.txt").write_text("x")
    (tmp_path / "secret.mp4").write_bytes(b"secret")
    client, _, indexer = make_client(cfg, tmp_path, samples_dir=str(samples))
    for name in ("missing.mp4", "notes.txt", "..secret.mp4"):
        r = client.post(f"/api/samples/{name}/index")
        assert r.status_code == 404 and "error" in r.json(), name
    # An encoded "/" no longer matches the route at all: it must simply not be served.
    assert client.post("/api/samples/..%2Fsecret.mp4/index").status_code != 200
    assert indexer.calls == 0
    client2, _, _ = make_client(cfg, tmp_path / "x")                # no samples folder at all
    assert client2.post("/api/samples/a.mp4/index").status_code == 404


def test_probe_runs_in_threadpool(cfg, tmp_path, monkeypatch):
    """ffprobe must run on a worker thread, not on the event loop (T09 Fix 4)."""
    import threading as th
    names = []
    original = media.probe
    monkeypatch.setattr(media, "probe", lambda p: names.append(th.current_thread().name) or original(p))
    client, _, _ = make_client(cfg, tmp_path)
    assert upload(client).status_code == 200
    assert names and names[0].startswith("AnyIO worker thread")


# --- T18: answer key and the "door opens" message -----------------------------------

EVENTS_HEADER = "clip_id,event_id,label,kind,start,end,method\n"
EVENTS_ROWS = [
    "test_g,gt-door-0,door_closing,action,7.8,10.3667,frame_annotation",
    "test_g,gt-door-1,door_closing,action,23.8,26.3667,frame_annotation",
    "test_g,gt-open-0,door_opening,aux,5.2333,7.3667,frame_annotation",
    "test_g,gt-open-1,door_opening,aux,21.2333,23.3667,frame_annotation",
    "test_g,gt-snd-0,gunshot,sound,24.1,24.4,measured_waveform",
    "test_other,gt-snd-0,dog_bark,sound,8.0,8.3,measured_waveform",
]


def _samples_with_manifest(tmp_path, manifest=True):
    root = tmp_path / "data"
    (root / "clips").mkdir(parents=True)
    for name in ("test_g.mp4", "test_nothing.mp4"):
        (root / "clips" / name).write_bytes(b"x")
    if manifest:
        (root / "manifest").mkdir()
        (root / "manifest" / "events.csv").write_text(EVENTS_HEADER + "\n".join(EVENTS_ROWS) + "\n")
    return str(root / "clips")


def test_truth_for_sample(cfg, tmp_path):
    client, _, _ = make_client(cfg, tmp_path, samples_dir=_samples_with_manifest(tmp_path))
    t = client.get("/api/samples/test_g.mp4/truth").json()
    assert t["available"] is True
    assert t["sounds"] == [{"label": "gunshot", "display": "gunshot", "start": 24.1, "end": 24.4}]
    assert t["door_closing"] == [{"start": 7.8, "end": 10.3667}, {"start": 23.8, "end": 26.3667}]
    assert t["door_opening"] == [{"start": 5.2333, "end": 7.3667}, {"start": 21.2333, "end": 23.3667}]
    assert client.get("/api/samples/test_nothing.mp4/truth").json() == {"available": False}


def test_truth_bad_names_and_missing_manifest(cfg, tmp_path):
    client, _, _ = make_client(cfg, tmp_path, samples_dir=_samples_with_manifest(tmp_path, manifest=False))
    assert client.get("/api/samples/test_g.mp4/truth").json() == {"available": False}
    for name in ("missing.mp4", "..secret.mp4", "notes.txt"):
        r = client.get(f"/api/samples/{name}/truth")
        assert r.status_code == 404 and "error" in r.json()
    assert client.get("/api/samples/..%2Fsecret.mp4/truth").status_code != 200


def test_truth_explicit_manifest_dir(cfg, tmp_path):
    clips = _samples_with_manifest(tmp_path)
    app = create_app(cfg, FakeIndexer(), str(tmp_path / "u"), samples_dir=clips, warm_up=False,
                     manifest_dir=str(tmp_path / "elsewhere"))
    assert TestClient(app).get("/api/samples/test_g.mp4/truth").json() == {"available": False}


@pytest.mark.parametrize("query", ["Find the gunshot sound when the door opens", "find the dog bark while doors open"])
def test_door_opens_message(cfg, tmp_path, query):
    client, app, _ = make_client(cfg, tmp_path)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    res = client.post(f"/api/videos/{vid}/search", json={"query": query}).json()
    assert res["supported"] is False
    assert res["message"] == "'door opening' is not supported yet — only 'door closes'."
    assert res["example"] == cfg.example_query and set(res["vocabulary"]) == {"sounds", "actions"}


def test_normal_query_unchanged_by_t18(cfg, tmp_path):
    """The API answer equals vms.search.search on the same index (no change to results)."""
    from vms.search import search
    client, app, indexer = make_client(cfg, tmp_path)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    # (overlap only: the fake index has supplied events but no raw scores for the baseline)
    api_answer = client.post(f"/api/videos/{vid}/search", json={"query": QUERY, "method": "overlap"}).json()
    assert api_answer == search(indexer.cache[vid], QUERY, cfg, "overlap") and len(api_answer["results"]) == 1
    # an unsupported query without "open" keeps the parser's own message
    res = client.post(f"/api/videos/{vid}/search", json={"query": "find the cat"}).json()
    assert res["message"].startswith("Sorry")
