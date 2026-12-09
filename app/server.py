"""FastAPI server: the HTTP API of PLAN §11 plus the static web page.

Run in Colab with:  uvicorn app.server:app --port 8000   (notebook 05 does this for you)
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from vms import media
from vms.config import AppConfig, load_config
from vms.indexer import video_id_for
from vms.jobs import JobManager
from vms.query import parse_query
from vms.search import search

CHUNK = 1024 * 1024                                # stream uploads 1 MiB at a time
SAMPLE_NAME = re.compile(r"^[A-Za-z0-9_.-]+\.mp4$")
DEFAULT_STATIC = Path(__file__).resolve().parent / "static"
NOT_CALIBRATED = ("'{display}' is not calibrated yet, so results would be unreliable. "
                  "Calibrated: gunshot, dog bark, door closing.")


class SearchBody(BaseModel):
    query: str
    method: Literal["overlap", "baseline"] = "overlap"


def error(status: int, message: str) -> JSONResponse:
    """Every error has the same shape: {"error": "..."}."""
    return JSONResponse(status_code=status, content={"error": message})


def _device(indexer) -> str:
    device = getattr(indexer, "device", None)
    if device:
        return device
    try:
        from vms.models import pick_device
        return pick_device()
    except ImportError:  # no torch installed (tests)
        return "cpu"


def _remove(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)


def create_app(cfg: AppConfig, indexer, upload_dir: str, samples_dir: str | None = None,
               static_dir: str | None = None, warm_up: bool = True, calibrated_only: bool = True) -> FastAPI:
    """Build the app. Models load in a background thread so /api/health answers at once.

    calibrated_only (demo safety, T09): refuse queries that use a class without
    calibration, because its scores are unreliable (e.g. "waving" in a video
    without people). This lives only in the web app; evaluation uses vms.search directly.
    """
    jobs = JobManager(indexer)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if warm_up:
            def load():
                try:
                    indexer.load_models()
                except Exception as exc:  # keep serving; uploads will report the problem
                    print(f"Model warm-up failed: {exc}")
            threading.Thread(target=load, daemon=True).start()
        yield

    app = FastAPI(title="Video Moment Search", lifespan=lifespan)
    app.state.jobs = jobs
    app.state.cfg = cfg

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return error(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError):
        return error(422, "Invalid request: send JSON like {\"query\": \"...\", \"method\": \"overlap\"}.")

    # ---- API routes (registered BEFORE the static mount at "/") -----------------

    @app.get("/api/health")
    def health():
        return {"status": "ok", "device": _device(indexer), "models_loaded": bool(indexer.models_loaded)}

    @app.get("/api/vocabulary")
    def vocabulary():
        item = lambda label: {"label": label, "display": cfg.classes[label].display,
                              "calibrated": cfg.classes[label].calibrated}
        return {"sounds": [item(l) for l in cfg.sound_labels()],
                "actions": [item(l) for l in cfg.action_labels()],
                "connectors": list(cfg.connectors), "example_query": cfg.example_query}

    @app.get("/api/samples")
    def samples():
        if not samples_dir or not os.path.isdir(samples_dir):
            return {"samples": []}
        names = [n for n in os.listdir(samples_dir)
                 if n.endswith(".mp4") and os.path.isfile(os.path.join(samples_dir, n))]
        names.sort(key=lambda n: (not n.startswith("test_"), n))   # test_ clips first
        return {"samples": [{"name": n, "size": os.path.getsize(os.path.join(samples_dir, n))} for n in names]}

    def sample_path(name: str) -> str | None:
        """Full path of a sample, or None. The strict name pattern (no "/", no leading "..") blocks path traversal."""
        path = os.path.join(samples_dir or "", name)
        if not samples_dir or not SAMPLE_NAME.match(name) or name.startswith("..") or not os.path.isfile(path):
            return None
        return path

    @app.get("/api/samples/{name}")
    def sample_file(name: str):
        path = sample_path(name)
        if path is None:
            return error(404, "Sample not found.")
        return FileResponse(path, media_type="video/mp4")

    @app.post("/api/samples/{name}/index")
    def index_sample(name: str):
        """Analyse a sample that is already on the server (no download + upload round trip)."""
        path = sample_path(name)
        if path is None:
            return error(404, "Sample not found.")
        video_id = video_id_for(path)          # same id as uploading the same bytes
        if jobs.get_index(video_id) is not None:
            return {"video_id": video_id, "state": "ready"}
        return {"video_id": video_id, "state": jobs.submit(video_id, path)["state"]}

    @app.post("/api/videos")
    async def upload(file: UploadFile = File(...)):
        if not (file.filename or "").lower().endswith(".mp4"):
            return error(400, "Please upload an MP4 file.")
        os.makedirs(upload_dir, exist_ok=True)
        tmp = os.path.join(upload_dir, f"tmp_{uuid.uuid4().hex}.mp4")
        try:
            digest, size = hashlib.sha256(), 0
            with open(tmp, "wb") as out:
                while chunk := await file.read(CHUNK):
                    size += len(chunk)
                    if size > cfg.max_bytes:          # stop reading as soon as it is too big
                        return error(413, "File is larger than 100 MiB.")
                    digest.update(chunk)
                    out.write(chunk)
            try:
                # ffprobe is a subprocess: run it in a worker thread so other requests are not frozen.
                info = await run_in_threadpool(media.probe, tmp)
                media.validate(info, cfg)
            except media.MediaError as exc:
                return error(400, str(exc))
            video_id = digest.hexdigest()[:16]
            final = os.path.join(upload_dir, f"{video_id}.mp4")
            if not os.path.exists(final):
                os.replace(tmp, final)                 # same file uploaded before: keep the old copy
            if jobs.get_index(video_id) is not None:
                return {"video_id": video_id, "state": "ready"}
            return {"video_id": video_id, "state": jobs.submit(video_id, final)["state"]}
        finally:
            _remove(tmp)                               # temp file never survives, on any path
            await file.close()

    @app.get("/api/videos/{video_id}/status")
    def status(video_id: str):
        st = jobs.status(video_id)
        if st is None and jobs.get_index(video_id) is not None:
            st = jobs.status(video_id)
        return st if st is not None else error(404, "Unknown video.")

    @app.post("/api/videos/{video_id}/search")
    def search_video(video_id: str, body: SearchBody):
        index = jobs.get_index(video_id)
        if index is None:
            st = jobs.status(video_id)
            if st is None:
                return error(404, "Unknown video.")
            if st["state"] == "error":
                return error(409, st["error"] or "Analysis failed.")
            return error(409, "Video is still being analysed.")
        if calibrated_only:
            parsed = parse_query(body.query, cfg)
            if parsed.supported:
                for label in (parsed.sound_label, parsed.action_label):
                    if not cfg.classes[label].calibrated:
                        return not_calibrated(label)
        return search(index, body.query, cfg, body.method)

    def not_calibrated(label: str) -> dict:
        """A PLAN §8 "unsupported" response explaining that this class is not calibrated."""
        return {"supported": False,
                "message": NOT_CALIBRATED.format(display=cfg.classes[label].display),
                "example": cfg.example_query,
                "vocabulary": {"sounds": [cfg.classes[l].display for l in cfg.sound_labels()],
                               "actions": [cfg.classes[l].display for l in cfg.action_labels()]}}

    # ---- the web page --------------------------------------------------------------
    app.mount("/", StaticFiles(directory=str(static_dir or DEFAULT_STATIC), html=True), name="static")
    return app


def create_app_from_env() -> FastAPI:
    """Build the app from environment variables (used by uvicorn in notebook 05)."""
    from vms.indexer import Indexer

    root = os.environ.get("VMS_ROOT", ".")
    cache_dir = os.environ.get("VMS_CACHE_DIR", "/content/vms_cache")
    upload_dir = os.environ.get("VMS_UPLOAD_DIR", "/content/vms_uploads")
    default_samples = os.path.join(root, "data", "clips")
    samples_dir = os.environ.get("VMS_SAMPLES_DIR") or (default_samples if os.path.isdir(default_samples) else None)
    cfg = load_config(os.path.join(root, "configs", "config.yaml"),
                      os.path.join(root, "configs", "calibration.json"))
    calibrated_only = os.environ.get("VMS_DEMO_CALIBRATED_ONLY", "1").strip().lower() not in ("0", "false", "no")
    return create_app(cfg, Indexer(cfg, cache_dir=cache_dir), upload_dir, samples_dir,
                      calibrated_only=calibrated_only)


_app: FastAPI | None = None


def __getattr__(name: str):
    """`app` is built lazily the first time someone asks for it (e.g. uvicorn "app.server:app"),
    so importing this module (tests) does not read the environment or the config."""
    global _app
    if name == "app":
        if _app is None:
            _app = create_app_from_env()
        return _app
    raise AttributeError(name)
