# T08 — Demo interface: a page that explains itself + one-click start

**Depends on:** T04, T06, T07 · **Commit prefix:** `T08:` · **Read first:** PLAN.md §8, §11, §12; the current `app/` and `notebooks/05_demo.ipynb`
**Deadline:** tonight. The instructor demo is tomorrow. Keep it simple and **do not break what works**: a fallback branch `demo-v1` keeps the current working version.

## Goal
Tomorrow the user presents **one browser page**, not five notebooks. The page must show, without any notebook:
1. **Try it:** pick a clip, ask a question, see **both methods side by side**, and **see why** on a timeline (sound score, door score, thresholds, events, overlap).
2. **How it works:** the pipeline in 4 plain-language steps.
3. **Results:** the evaluation tables and figures from `results/`.

Starting it must take **one notebook cell** that ends by printing the link.

## Out of scope
Models, calibration, metrics, data. No new Python dependencies. No CDN or external JS/CSS (everything in `app/static/`).

## 1. API additions (`vms/search.py`, `app/server.py`)
**a) `timeline` in the search response.** For supported queries, `search()` adds:
```json
"timeline": {
  "duration": 30.0, "grid": [0.0, 0.25, ...],
  "sound":  {"label": "gunshot", "display": "gunshot", "threshold": 0.7, "scores": [...], "events": [Event dicts]},
  "action": {"label": "door_closing", "display": "door closing", "threshold": 0.7, "scores": [...], "events": [...]},
  "joint":  {"threshold": 0.7, "scores": [...]}          // only when method == "baseline"
}
```
- `scores` = `gated_norm_scores(...)` as plain floats (same numbers the method used). `events` = `class_events(...)` (refined sound events, as used by the overlap rule).
- For a label in `index.supplied_events`, `scores` is `[]` and `events` are the supplied ones.
- Add it in a helper `timeline_for(index, sound_label, action_label, cfg, method) -> dict`. Existing keys of the response stay unchanged.

**b) `GET /api/results`.** Reads `<root>/results/` if present:
`{"available": true, "summary_md": <text of summary.md or "">, "metrics": [rows of metrics.csv], "headline": [rows of headline.csv],
"detection": [rows of detection.csv], "timing": [rows of timing.csv], "figures": ["figures/<name>.png", ...]}`. If the folder is missing: `{"available": false}`.
Use `csv.DictReader` (numbers stay strings, which is fine). NaN-safe.
**c) `GET /api/results/files/{path}`** serves only `*.png` files inside `results/figures/` (same filename regex style as samples; anything else → 404).
`create_app(...)` gets an optional `results_dir: str | None` (from env `VMS_RESULTS_DIR`, default `<root>/results`).

## 2. The page (`app/static/`): three tabs, projector-friendly
Files: `index.html`, `style.css`, `app.js` (flow + tabs), `timeline.js` (canvas drawing), `results.js` (Results tab). Plain JS, comments, no build step.
Big readable text (base 17 px), high contrast, light background, max width ~1200 px, works at 1366×768.

**Header:** "Video Moment Search" + one line: *Find the moment a sound happens while an action is happening in a video.* Tabs: **Try it · How it works · Results**.

**Tab "Try it"** (default):
- Left column: **sample picker** (dropdown, `test_*_doc_*` clips listed first, with friendly labels, e.g. "Gunshot during the door closing (24.1 s)" for
  `test_gun_B_doc_overlap`, "Gunshot after the door closed (27.1 s)" for `test_gun_B_doc_wrongtime`, same for `bark_B`; other clips keep their file name),
  "or upload your own MP4", the video, status + progress bar (as now).
- Right column: question box + **example chips** (click = fill the box + search): "Find the gunshot sound while the door closes",
  "Find the dog bark while the door closes", "Find the gunshot when the door closes". Search button. One click runs **both methods**
  (two requests) and shows two result cards side by side: **"Our method — overlap rule"** and **"Baseline — average score"**.
  Each card lists result buttons (as now: click → seek to `sound.start` and play) or "No match found."
  Under the overlap card, one plain sentence explaining the outcome, built from the response:
  - results → "The {sound} at {s.start:.2f}–{s.end:.2f} s happens while the {action} is detected ({a.start:.2f}–{a.end:.2f} s), so it is returned."
  - no results, sound events exist → "The {sound} was heard at {..} s, but no {action} was detected at that time, so nothing is returned."
  - no sound events → "No {sound} was heard in this clip."
- **Timeline** under the video (full width, `<canvas>`), drawn from the overlap response's `timeline`:
  two lanes, *Sound: gunshot* and *Action: door closing*; each lane = score line (0–1), dashed threshold line, filled bars for events;
  the overlap of a returned result shaded across both lanes; x-axis in seconds; a vertical **playhead** following `video.currentTime`
  (`timeupdate` + `requestAnimationFrame` while playing). Clicking the canvas seeks the video. Legend: "line = model score · dashed = threshold · bar = detected event".
  Redraw on window resize.
- Keep: generation token, relative URLs, client-side checks, unsupported-query message + example.

**Tab "How it works"** (static HTML, plain words, no jargon without a one-line explanation):
1. **Listen** — every 0.25 s, the audio model CLAP compares 1 second of sound with text like "the sound of a gunshot" and gives a score.
2. **Watch** — every 0.25 s, the video model X-CLIP compares 8 frames from 2 seconds of video with text like "a door closing".
3. **Find events** — where a score passes its threshold, we mark an event with a start and an end time. Silent audio and frozen video are ignored.
4. **Match** — a sound is returned only if its event **overlaps in time** with the action's event. Events that only touch do not count.
Then a small static diagram (inline SVG or CSS boxes) of two time bars: "overlap → match" and "no overlap → no match".
Then: "Baseline for comparison: average the two scores at each moment and threshold the average." Then the supported words (from `api/vocabulary`)
and the note "Calibrated on validation clips: gunshot, dog bark, door closing."

**Tab "Results"** (from `api/results`): headline pair table first (title "The scope document's paired test"), then the main metrics table for
refine = on (columns: method, positive retrieval, false-match rate, wrong-time FMR, absent-sound FMR, instance F1), then recognition accuracy,
mean inference time, then the figures. If `available` is false: "No results folder found — run notebook 04 and add results/ to the repo."
Numbers shown with 2–3 decimals.

## 3. One-click start (`vms/demo.py` + `notebooks/05_demo.ipynb`)
```python
def start_demo(root: str = "/content/vms", port: int = 8000, cache_dir: str = "/content/vms_cache",
               preindex: tuple[str, ...] = ("test_gun_B_doc_overlap.mp4", "test_gun_B_doc_wrongtime.mp4",
                                            "test_bark_B_doc_overlap.mp4", "test_bark_B_doc_wrongtime.mp4"),
               tunnel: bool = False) -> str
    # builds data if data/clips is missing (scripts/prepare_data.py all), sets env vars, starts uvicorn in a daemon thread
    # (skip if already up), waits for models_loaded (prints progress dots), pre-indexes the samples through the HTTP API,
    # then returns the URL: google.colab.output.serve_kernel_port_as_window(port) when tunnel is False,
    # else starts cloudflared and returns the trycloudflare URL. Prints clear messages at each step.
```
Notebook 05 becomes: markdown (3 lines: "Run the first cell. Click the link. If the link does not open, run the second cell."),
**cell 1** = the shared setup lines + `from vms.demo import start_demo; start_demo()`, **cell 2** = `start_demo(tunnel=True)`.

## Tests (CPU, offline)
- `search()` response has `timeline` with the right keys and lengths for both methods; supplied-events index → `scores == []`, events present.
- `/api/results` with a temp results dir (one csv of each + one png + summary.md) → available + rows; missing dir → `{"available": false}`.
- `/api/results/files/...`: png in figures → 200; `../`, non-png, missing → 404.
- `GET /` still returns HTML containing the three tab names. All earlier tests pass.

## Acceptance
`pytest -q` passes. In Colab (user): notebook 05 cell 1 alone ends with a working link; the four doc samples are instant; the gunshot pair shows
1 result vs "No match found." with the explanation sentence and the timeline; the Results tab shows the tables (after the planner commits `results/`).

## Reviewer focus
Nothing in the existing search results changed (only the added `timeline` key); path traversal on the new file route; the JS still drops late responses
(generation token) for both parallel requests; the page is readable on a projector; no external resources.

## Hand-back
Summary + pytest result + "Run notebook 05 cell 1 and click the link."
