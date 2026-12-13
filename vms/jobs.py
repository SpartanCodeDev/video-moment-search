"""Background indexing jobs for the web app (PLAN §11).

Uploads must answer quickly, but indexing takes seconds to minutes, so it runs in
a background thread. There is exactly ONE worker thread: the GPU is shared and
two models running at once would only slow each other down (or run out of memory).
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor

from vms import media
from vms.media import MediaError
from vms.types import VideoIndex

ACTIVE_STATES = ("queued", "processing", "ready")


class JobManager:
    """Keeps one status dict per video id and runs indexing jobs one at a time."""

    def __init__(self, indexer, cfg=None):
        self.indexer = indexer
        self.cfg = cfg if cfg is not None else getattr(indexer, "cfg", None)   # needed to convert uploads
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

    def submit(self, video_id: str, path: str, source: str | None = None) -> dict:
        """Queue indexing for a video. Does nothing if it is already queued, running or ready.

        With `source` (an uploaded original), the job first converts it into `path`
        (T18): conversion can take minutes, so it never runs inside the upload request.
        """
        with self._lock:
            job = self._jobs.get(video_id)
            if job is None or job["state"] not in ACTIVE_STATES:
                self._set(video_id, state="queued", progress=0.0, stage="queued", error=None)
                if source is not None:
                    self._set(video_id, notes=[], converted=False)
                self._futures[video_id] = self._executor.submit(self._run, video_id, path, source)
        return self.status(video_id)

    def is_active(self, video_id: str) -> bool:
        """Queued, running or ready (used to avoid overwriting a file a job may be reading)."""
        with self._lock:
            job = self._jobs.get(video_id)
            return job is not None and job["state"] in ACTIVE_STATES

    def status(self, video_id: str) -> dict | None:
        """A copy of the job's status dict, or None for an unknown id."""
        with self._lock:
            job = self._jobs.get(video_id)
            if job is None:
                return None
            copy = dict(job)
            if "notes" in copy:
                copy["notes"] = list(copy["notes"])
            return copy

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

    def _convert(self, video_id: str, path: str, source: str) -> bool:
        """First stage of an upload job: make `path` an MP4 we can analyse. False on failure."""
        with self._lock:
            self._set(video_id, state="processing", stage="converting", progress=0.0)
        try:
            notes = media.normalize_video(source, path, self.cfg)
        except MediaError as exc:              # message is already user-friendly
            with self._lock:
                self._set(video_id, state="error", error=str(exc))
            return False
        except Exception as exc:
            with self._lock:
                self._set(video_id, state="error", error=f"Analysis failed: {exc}")
            return False
        finally:
            if os.path.exists(source):         # the original is not needed any more
                os.remove(source)
        with self._lock:
            self._set(video_id, notes=notes, converted=bool(notes), progress=0.05)
        return True

    def _run(self, video_id: str, path: str, source: str | None = None) -> None:
        """Runs in the worker thread. Never raises: errors become state 'error'."""
        start = 0.0
        if source is not None:
            if not self._convert(video_id, path, source):
                return
            start = 0.05                       # indexing progress is scaled into 0.05 .. 1

        def progress(fraction: float, stage: str) -> None:
            with self._lock:
                self._set(video_id, progress=start + (1 - start) * float(fraction), stage=stage)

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
