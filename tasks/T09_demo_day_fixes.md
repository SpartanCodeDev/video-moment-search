# T09 — Demo-day fixes (safe, no re-calibration)

**Depends on:** T04 (T08 is shelved — build on the current T04 page on `main`) · **Commit prefix:** `T09:` · **Read first:** PLAN.md §5, §8, §11, §12, §15; `app/`, `notebooks/05_demo.ipynb`, `configs/calibration.json`
**Deadline:** tonight. The instructor demo is tomorrow morning. Rule #1: **do not break what works.** The `demo-v1` branch is the fallback (it exists on origin; do not move or delete it).

## Out of scope (do NOT touch)
`vms/models.py`, `vms/indexer.py`, `vms/calibrate.py`, `vms/evaluate.py`, `vms/events.py`, `vms/matcher.py`, `vms/baseline.py`, `vms/query.py`,
`configs/calibration.json`, prompts, thresholds, motion gate, metrics, test clips. Anything that would change a number in `results/` is out of scope.
No new Python dependencies. No CDN JS/CSS.

## Fix 1 — Uncalibrated classes must not produce matches in the demo
Problem (seen live): "Find the gunshot while someone waves" on `test_gun_B_doc_overlap` returns a match ("waving" 20.88–26.88 s) — there is no person in the video.
Action scores are a softmax over only 3 actions, so with nothing matching, the probability mass goes to "waving". Only `dog_bark`, `gunshot`, `door_closing` are calibrated (PLAN D5).
- In `app/server.py` only (NOT in `vms/search.py`, evaluation must keep using all classes): add `create_app(..., calibrated_only: bool = True)`,
  from env `VMS_DEMO_CALIBRATED_ONLY` (default `"1"`).
- When on, `POST /api/videos/{id}/search` runs `parse_query` first; if the sound or action label has `calibrated == False`, return a §8 unsupported response with
  `message = "'<display>' is not calibrated yet, so results would be unreliable. Calibrated: gunshot, dog bark, door closing."`, the normal `example`, and `vocabulary`.
- `GET /api/vocabulary` unchanged (it already has `calibrated`). The page shows only calibrated classes in the hint line, and lists the others as "(not calibrated)".
- Tests (offline): waving query → `supported: false` with that message when on; normal result when `calibrated_only=False`.

## Fix 2 — Tunnel / server that survives the demo
Problem (seen live): the trycloudflare link died mid-session with HTTP 530 and never recovered.
In `notebooks/05_demo.ipynb` (keep cells thin; put the logic in a new small `vms/tunnel.py`):
- `start_tunnel(port) -> str`: start cloudflared, return the URL (as now).
- `watch_tunnel(port, interval=20)`: daemon thread; every `interval` s GET `<url>/api/health` (timeout 5 s). After 2 consecutive failures: if `localhost:<port>/api/health` still answers,
  kill cloudflared, start a new one and **print the new link in big text** (`IPython.display.HTML`, `<h2>`). If localhost is also dead, print "Server is down — re-run the start cell."
- Keep the Colab port-proxy link as well (`output.serve_kernel_port_as_window`) and add `serve_kernel_port_as_iframe(8000, height=900)` as a third option.
- Last cell: a short "If the link dies" checklist in markdown (re-run start cell; open the new link; fallback: `git checkout demo-v1`).

## Fix 3 — "Try a sample" without the round trip
Problem: the page downloads the sample MP4 from the server and uploads it straight back through the tunnel (slow and fragile on a bad connection).
- New `POST /api/samples/{name}/index` (same name regex + existence check as `GET /api/samples/{name}`, else 404): compute `video_id` from the file,
  `jobs.submit(video_id, path)` (or `ready` if cached), return `{"video_id", "state"}` exactly like `POST /api/videos`.
- Page: the sample button still downloads the sample once as a Blob and previews it from a **local object URL** (as now — local playback keeps seeking reliable
  even if the server or tunnel does not support HTTP range requests), but it **no longer uploads it back**: it calls the new endpoint instead,
  then the normal polling/ready flow. Uploading your own MP4 is unchanged. Keep the generation token checks.
- Tests: valid name → 200 with a video_id; bad/missing name → 404; same id as uploading the same bytes.

## Fix 4 — Don't block the server during uploads
`upload()` is `async` but calls `media.probe` (ffprobe subprocess) synchronously, which freezes all requests (incl. status polling) meanwhile.
Wrap it: `info = await run_in_threadpool(media.probe, tmp)` (`from starlette.concurrency import run_in_threadpool`). Same for writing chunks is not needed.

## Fix 5 — Friendlier query wording (page only)
Under the search box, show clickable example chips: "Find the gunshot sound while the door closes",
"Find the dog bark while the door closes", "Find the gunshot when the door closes". On an unsupported query, also show
"Use: <sound> while/when <action>, e.g. …". Do NOT change the parser.

## Fix 6 — Honest results write-up — **PLANNER does this, not the writer**
`results/` is not in the repo yet and the writer cannot run notebook 04. The planner writes `results/FINDINGS.md` from the real notebook 04
output (the user uploads `results.zip`). Writer: skip this section entirely. Kept below for the record.

In `results/summary.md` (create the section if missing) add **"What the evaluation shows"**, written from the actual numbers in `results/metrics.csv` and `configs/calibration.json`:
- whether overlap beats baseline on false-match rate and instance F1 (on val they did not: FMR 0.29 vs 0.25, F1 0.52 vs 0.67 — use the test numbers if available);
- wrong-time FMR is 0 for **both** methods, because the motion gate already zeroes the door score after it closes → the paired test does not separate the methods;
- `credited_empty_wrong_time` value and why (detected door ≈ 23.38–24.88 vs GT 23.80–26.37, tIoU ≈ 0.36 < 0.5);
- "Future work": background/"door opening" prompts in the action softmax, hysteresis thresholds, boundary-test clips (sound at door end + 0.25/0.5/1.0 s), tIoU 0.3 reporting.
Numbers must be copied from files, never invented. If `results/` is missing, stop and report: the user must run notebook 04 first.

## Acceptance
1. `pytest -q` passes offline (old tests unchanged + new ones).
2. In Colab: run notebook 05 top to bottom → link printed → sample `test_gun_B_doc_overlap` → "Find the gunshot sound while the door closes" returns 24.10–24.40 s;
   `test_gun_B_doc_wrongtime` → "No match found."; "…while someone waves" → the not-calibrated message.
3. Kill cloudflared by hand (`!pkill cloudflared`) → within ~60 s a new link is printed and works.
4. `git diff --stat` touches only `app/`, `notebooks/05_demo.ipynb`, `vms/tunnel.py`, `tests/`.

## Reviewer focus
No change in search results for calibrated queries (compare with `demo-v1` on the two doc clips) · evaluation code path untouched · generation token still guards the new sample flow · watchdog cannot start two cloudflared processes at once.