"""Background indexing jobs for the web app (PLAN §11).

Uploads must answer quickly, but indexing takes seconds to minutes, so it runs in
a background thread. There is exactly ONE worker thread: the GPU is shared and
two models running at once would only slow each other down (or run out of memory).
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor

from vms.media import MediaError
from vms.types import VideoIndex

ACTIVE_STATES = ("queued", "processing", "ready")


class JobManager:
    """Keeps one status dict per video id and runs indexing jobs one at a time."""

    def __init__(self, indexer):
        self.indexer = indexer
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()          # guards _jobs, _indexes and _futures
        self._jobs: dict[str, dict] = {}
        self._indexes: dict[str, VideoIndex] = {}
        self._futures: dict[str, Future] = {}

    # -- state helpers (call with the lock held) --------------------------------

    def _set(self, video_id: str, **changes) -> None:
        self._jobs.setdefault(video_id, {"video_id": video_id, "state": "queued", "progress": 0.0,
                                         "stage": "queued", "error": None}).update(changes)

    # -- public API ----------------------------------------------------------------

    def submit(self, video_id: str, path: str) -> dict:
        """Queue indexing for a video. Does nothing if it is already queued, running or ready."""
        with self._lock:
            job = self._jobs.get(video_id)
            if job is None or job["state"] not in ACTIVE_STATES:
                self._set(video_id, state="queued", progress=0.0, stage="queued", error=None)
                self._futures[video_id] = self._executor.submit(self._run, video_id, path)
        return self.status(video_id)

    def status(self, video_id: str) -> dict | None:
        """A copy of the job's status dict, or None for an unknown id."""
        with self._lock:
            job = self._jobs.get(video_id)
            return dict(job) if job is not None else None

    def get_index(self, video_id: str) -> VideoIndex | None:
        """The finished index: from memory, else from the disk cache (which marks the video ready)."""
        with self._lock:
            if video_id in self._indexes:
                return self._indexes[video_id]
        cached = self.indexer.load_cached(video_id)
        if cached is None:
            return None
        with self._lock:
            self._indexes[video_id] = cached
            self._set(video_id, state="ready", progress=1.0, stage="done", error=None)
        return cached

    def wait(self, video_id: str, timeout: float | None = None) -> dict | None:
        """Block until this video's job has finished (used by tests and scripts)."""
        with self._lock:
            future = self._futures.get(video_id)
        if future is not None:
            future.result(timeout=timeout)
        return self.status(video_id)

    # -- worker --------------------------------------------------------------------

    def _run(self, video_id: str, path: str) -> None:
        """Runs in the worker thread. Never raises: errors become state 'error'."""
        def progress(fraction: float, stage: str) -> None:
            with self._lock:
                self._set(video_id, progress=float(fraction), stage=stage)

        with self._lock:
            self._set(video_id, state="processing", stage="starting")
        try:
            index = self.indexer.index_video(path, video_id, progress=progress)
        except MediaError as exc:              # message is already user-friendly
            with self._lock:
                self._set(video_id, state="error", error=str(exc))
        except Exception as exc:               # anything else: keep the server alive, report it
            with self._lock:
                self._set(video_id, state="error", error=f"Analysis failed: {exc}")
        else:
            with self._lock:
                self._indexes[video_id] = index
                self._set(video_id, state="ready", progress=1.0, stage="done", error=None)
