# T18 — Your own videos + clearer answers (uploads, answer key, auto-jump, better messages)

**Branch:** `main` (app only — no model, threshold or result changes) · **Commit prefix:** `T18:` · **Depends on:** T09
**Fallback:** branch `demo-t09` = the current working app. **Read first:** PLAN.md §8, §11, §12; `app/server.py`, `app/static/*`, `vms/media.py`

## Problems reported by the user (13 Dec, live in Colab)
1. **"I cannot upload a video of my own choice."** The file picker only accepts `.mp4`; the server rejects anything that is not
   `.mp4` + H.264 + AAC. Phone videos are often `.mov` / HEVC, screen recordings often have no audio track, many are longer than 60 s.
2. **"It doesn't go to the timestamp."** After a search nothing moves until a result is clicked; with no result there is nothing to see.
3. **"Find the gunshot sound when the door opens"** gives a generic error. `door opening` is not in the vocabulary (only `door closes`),
   and the message does not say what *can* be asked.
4. The user cannot check whether a sample clip is right: nothing shows where the sound and the door motions really are.

## Out of scope
`vms/models.py`, `indexer.py`, `calibrate.py`, `evaluate.py`, `events.py`, `matcher.py`, `baseline.py`, `query.py`, `search.py` scoring,
configs, thresholds, data. Search results for the same query on the same clip must not change.

## A. Accept common videos and convert them (`vms/media.py`, `app/server.py`, page)
```python
def normalize_video(src: str, dst: str, cfg: AppConfig) -> list[str]
    # Returns user-facing notes. Steps:
    # 1. probe(src). No video stream → MediaError("This file has no video.").
    # 2. Already .mp4 + H.264 + AAC + duration <= cfg.max_duration_s → copy the file unchanged (keeps the same bytes, so the
    #    video_id of sample clips stays the same) and return [].
    # 3. Otherwise ffmpeg (argument list, run in a worker thread by the caller):
    #    -i src [-f lavfi -i anullsrc=r=48000:cl=mono  when there is no audio] -t {max_duration_s}
    #    -map 0:v:0 -map 0:a:0 (or -map 1:a:0 for the silent track) -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p
    #    -vf "scale='min(1280,iw)':-2" -r 30 -c:a aac -b:a 128k -ar 48000 -ac 1 -shortest -movflags +faststart dst
    #    Notes: "Converted to MP4 (H.264 + AAC) so it can be analysed." · "Trimmed to the first 60 seconds." (if longer)
    #    · "This video had no sound, so a silent track was added — no sounds can be found in it." (if no audio)
    # 4. validate(probe(dst), cfg) as before.
```
- Upload endpoint: accept any filename; keep the 100 MiB limit on the uploaded bytes (413). Save the upload, run
  `normalize_video` with `run_in_threadpool`, compute `video_id` from the **normalized** file, continue as now.
  Response adds `"notes": [...]` and `"converted": bool`. MediaError → 400 with its message.
- New `GET /api/videos/{video_id}/file` → the normalized MP4 (404 if unknown).
- Page: picker `accept="video/*,.mp4,.mov,.m4v,.webm,.mkv,.avi"`; client size check stays (100 MiB); **remove the client-side 60-s
  rejection** (the server trims now). Show the notes in the status line. If `converted` is true, fetch `api/videos/<id>/file` as a Blob and
  switch the player to its object URL (browsers cannot play some originals, e.g. HEVC `.mov` in Chrome). Keep the generation token.

## B. Answer key for sample clips (so the user can check the timing)
- New `GET /api/samples/{name}/truth` (same name rules as the other sample routes): reads `data/manifest/events.csv` rows of that clip →
  `{"sounds": [{"label","display","start","end"}], "door_closing": [{"start","end"}], "door_opening": [{"start","end"}]}`
  (`door_opening` from the `aux` rows). Missing manifest or clip → `{"available": false}`.
- Page, when a sample is loaded: a line under the player
  **"Answer key — gunshot at 24.10–24.40 s · door closes 7.80–10.37 s, 23.80–26.37 s · door opens 5.23–7.37 s, 21.23–23.37 s"**
  where each time is a link that seeks the video there. Hidden for uploaded videos.

## C. Jump automatically and explain
- After a search with results: set `video.currentTime = results[0].sound.start`, **pause**, and mark that result button as active.
  Clicking any result still seeks and plays (as now).
- Under the results, one plain sentence (built in JS from the response):
  - results → "The {sound} at {s:.2f}–{e:.2f} s happens while the {action} is detected ({a:.2f}–{b:.2f} s), so it is returned."
  - no results → "No {sound} was found overlapping a detected {action} in this clip."
- Unsupported query: replace the generic text with the server message **plus** "You can ask about — sounds: gunshot, dog bark ·
  actions: door closes. Example: …". If the query contains "open" (e.g. "door opens"), the server returns
  `"'door opening' is not supported yet — only 'door closes'. Door opening is planned (see PLAN_V2)."` Do this in `app/server.py`
  **before** calling `search()`: only when `parse_query` says unsupported and the lowercased text contains `"open"`. The parser is not changed.

## Tests (CPU, offline; ffmpeg-based ones skip if ffmpeg is missing)
- `normalize_video`: compliant MP4 → copied byte-for-byte, no notes; an `.avi` (mpeg4 + mp3 or pcm, lavfi testsrc+sine, 2 s) → converted,
  H.264/AAC, note present; a video **without audio** → silent AAC track + note; a 61-s low-res clip → trimmed to ≤ 60.05 s + note;
  an audio-only file → "This file has no video."
- Upload API: `.mov`/`.avi` name accepted; response has `notes`/`converted`; `/api/videos/{id}/file` serves it; unknown id → 404.
- `/api/samples/{name}/truth` with a temp manifest → correct intervals incl. `door_opening`; bad name → 404; missing manifest → available false.
- "door opens" query → the specific message; a normal query → unchanged response (compare with the existing search tests).
- All earlier tests pass.

## Acceptance (user, Colab notebook 05)
1. Upload a phone video (`.mov` or `.mp4`) → it is accepted, notes shown, analysed, and it plays.
2. Sample `test_gun_B_doc_overlap` → the answer key shows gunshot ≈ 24.10 s inside the door closing 23.80–26.37 s; clicking the times seeks there.
3. "Find the gunshot sound while the door closes" → the player jumps to 24.10 s and the explanation sentence appears.
4. "Find the gunshot sound when the door opens" → the "not supported yet" message with the list of what can be asked.

## Reviewer focus
Compliant files are not re-encoded (sample video_ids unchanged); ffmpeg runs off the event loop; temp files removed on every path;
no change to search results; path checks on the new routes; generation token covers the new fetches.

## Hand-back
Summary + pytest result + "Run notebook 05 and do the 4 acceptance checks."
