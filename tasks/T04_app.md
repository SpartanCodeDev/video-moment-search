# T04 — FastAPI server + web page + job runner (notebook 05 = demo)

**Depends on:** T02, T03 · **Commit prefix:** `T04:` · **Read first:** PLAN.md §8, §11, §12, §13

## Goal
The browser app from the scope document, served from Colab: upload a clip, watch analysis progress, type a query, click a result to jump to the sound.

## Files to create (only these)
`vms/jobs.py`, `app/__init__.py`, `app/server.py`, `app/static/index.html`, `app/static/app.js`, `app/static/style.css`,
`notebooks/05_demo.ipynb`, `tests/test_api.py`.

## vms/jobs.py
```python
class JobManager:
    def __init__(self, indexer): ...      # ThreadPoolExecutor(max_workers=1) — one GPU job at a time; state guarded by threading.Lock
    def submit(self, video_id: str, path: str) -> dict          # no-op if already queued/processing/ready; returns status()
    def status(self, video_id: str) -> dict | None
        # {"video_id", "state": "queued"|"processing"|"ready"|"error", "progress": float, "stage": str, "error": str|None}
    def get_index(self, video_id: str) -> VideoIndex | None    # memory first, then indexer.load_cached(video_id) (marks it ready)
```
The worker calls `indexer.index_video(path, video_id, progress=...)`; any exception → state `error` with `str(exc)` (MediaError text as is;
other errors prefixed "Analysis failed: ").

## app/server.py
```python
def create_app(cfg: AppConfig, indexer, upload_dir: str, samples_dir: str | None = None,
               static_dir: str | None = None, warm_up: bool = True) -> FastAPI
app = create_app_from_env()   # module-level, built lazily on import
```
- `create_app_from_env()` reads env vars: `VMS_ROOT` (repo root, default `.`), `VMS_CACHE_DIR` (`/content/vms_cache`),
  `VMS_UPLOAD_DIR` (`/content/vms_uploads`), `VMS_SAMPLES_DIR` (default `<root>/data/clips` if it exists, else none).
  Loads `load_config(<root>/configs/config.yaml, <root>/configs/calibration.json)`.
- Warm-up: a FastAPI **lifespan** handler starts a daemon thread that calls `indexer.load_models()` (so `/api/health` answers immediately).
  `warm_up=False` in tests.
- Endpoints exactly as PLAN §11. API routes are registered **before** mounting static files at `/` (`StaticFiles(directory=static_dir, html=True)`).
- Upload: stream `UploadFile` in 1 MiB chunks to `upload_dir/tmp_<uuid>.mp4` while updating a sha256 and a byte count;
  over `cfg.max_bytes` → delete the temp file, 413. Extension check before reading. Then `probe` + `validate` (MediaError → 400, delete temp).
  `video_id` = first 16 hex of the digest; move to `upload_dir/<video_id>.mp4` (if it already exists, delete the temp copy);
  if an index is available (`jobs.get_index`) → state `ready`; else `jobs.submit`. Response `{"video_id", "state"}`.
- Search: unknown id → 404; not ready → 409 `{"error": "Video is still being analysed."}`; body validated with a Pydantic model
  (`query: str`, `method: Literal["overlap","baseline"] = "overlap"`); response = `vms.search.search(index, query, cfg, method)`.
- Samples: list only `*.mp4` files directly inside `samples_dir`, sorted by name, `test_` clips first.

## app/static (plain HTML/CSS/JS, no build step, no external CDN)
Implement PLAN §12 exactly. Layout top to bottom:
1. Title "Video Moment Search" + one-line help + vocabulary hint from `api/vocabulary` ("Sounds: … · Actions: …").
2. File input (`accept=".mp4,video/mp4"`) and a "Try a sample" `<select>` + button (hidden if `api/samples` is empty).
   A sample is fetched as a Blob → `new File([blob], name, {type: "video/mp4"})` → exactly the same flow as a local file.
3. `<video controls>` preview from `URL.createObjectURL(file)`.
4. Status line + `<progress>` (upload, then analysis via polling `api/videos/<id>/status` every 500 ms until ready/error).
5. Query `<input>` (placeholder = example query) + method `<select>` (Overlap (main) / Baseline) + Search button — disabled until ready.
   Enter key submits.
6. Results list: one `<button>` per result: `"{sound display} {start:.2f}–{end:.2f} s · {action display} {start:.2f}–{end:.2f} s (overlap {o:.2f} s)"`.
   Click → `video.currentTime = result.sound.start` (unrounded number from JSON) then `video.play()`.
   Empty → "No match found." Unsupported → the message + the example as a clickable link that fills the box.
- Client-side checks before upload: `.mp4` and size ≤ 100 MiB, and after `loadedmetadata` duration ≤ 60 s (server still validates). Errors shown in the status line.
- **Generation token:** a global counter incremented on every new clip; each fetch/poll captures it and drops its result if the counter changed.
  New clip → stop polling, clear results and query, revoke the previous object URL.
- Only relative URLs (`api/...`). Keep `app.js` under ~250 lines, with comments.

## notebooks/05_demo.ipynb
1. Markdown: how to use the demo (3 steps). 2. Setup (PLAN §13); build data if missing (so samples exist).
3. Start the server in a background thread: set env vars, `uvicorn.Config("app.server:app", host="0.0.0.0", port=8000, log_level="warning")`,
   `threading.Thread(target=uvicorn.Server(config).run, daemon=True).start()`; poll `http://localhost:8000/api/health` until it answers, then until `models_loaded`.
4. Open the page: `from google.colab import output; output.serve_kernel_port_as_window(8000)` (prints a link) — plus a markdown note to use the next cell if the link doesn't work.
5. Fallback: download `cloudflared-linux-amd64` from the GitHub releases page, run `cloudflared tunnel --url http://localhost:8000` in the background, print the `trycloudflare.com` URL from its log.
6. Optional pre-index cell: index `test_gun_B_doc_overlap` and `test_gun_B_doc_wrongtime` so the live demo is instant.

## Tests — tests/test_api.py (FastAPI TestClient; no models, no GPU)
Use a fake indexer object with `models_loaded`, `load_models()`, `load_cached()` and `index_video()` that returns a `VideoIndex`
with `supplied_events` (bark 24.1–24.6, door 23.8–25.367). Monkeypatch `probe`/`validate` where needed (or use a tiny lavfi MP4 if ffmpeg exists).
Cases: health; vocabulary lists 4 sounds + 3 actions; upload → id + state; status reaches `ready` (wait on the executor);
search returns the one bark result; moved-bark index → "No match found."; unsupported query shape; search before ready → 409;
unknown id → 404 (status and search); 413 for an oversized upload (set `cfg.max_bytes` tiny in the test); wrong extension → 400;
`GET /api/samples` with a temp dir containing `a.mp4` and `b.txt` → only `a.mp4`; `GET /api/samples/../x.mp4` style names → 404;
`GET /` returns HTML.

## Acceptance
- `pytest -q` passes.
- In Colab (user): notebook 05 opens the page; a sample clip analyses and the query "Find the gunshot sound while the door closes" returns
  a result on `test_gun_B_doc_overlap` and "No match found." on `test_gun_B_doc_wrongtime` (once calibration exists; before calibration results may differ).

## Reviewer focus
Upload size enforcement while streaming, temp-file cleanup on every error path, single worker, routes before static mount, path traversal on samples,
generation-token logic in JS, unrounded seek value, relative URLs.

## Hand-back
Summary + test result + "Run notebook 05 in Colab and try the two doc clips."
