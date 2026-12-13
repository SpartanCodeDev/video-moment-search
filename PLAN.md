# Video Moment Search — Master Plan

> **Owner: PLANNER chat.** Writer and reviewer read this file before every task and never edit it.
> If anything here is wrong, contradictory or impossible, **stop and report it** — the planner fixes this file.
> Version 1 · 2 Dec 2026 · Deadline ≈ 3 Dec 2026 midday (Pakistan time)

---

## 0. In plain words

The user uploads a short MP4, types *"Find the gunshot sound while the door closes"*, and gets every moment where that
sound happens **during** that action. Clicking a result jumps the video to the sound.

Two pretrained models do the "seeing" and "hearing" (no training):
- **CLAP** scores short pieces of audio against sound descriptions.
- **X-CLIP** scores short pieces of video against action descriptions.

Simple rules then turn scores into events and keep a sound only if it **overlaps in time** with the action.
We compare this against a simpler baseline (averaging the two scores) on a small, controlled test set and report the numbers
in Colab notebooks.

---

## 1. Fixed decisions

| #  | Decision |
|----|----------|
| D1 | Start fresh. No archived prototype exists for us. |
| D2 | Everything runs on **Google Colab** (GPU if available; CPU must also work, just slower). The web app runs inside Colab and opens in the user's browser through Colab's port proxy (fallback: cloudflared quick tunnel). |
| D3 | Zero-shot pretrained models only: `laion/larger_clap_general` and `microsoft/xclip-base-patch32`. Pin `transformers==4.46.3`. Never pin or reinstall `torch` (use Colab's). |
| D4 | Evaluation = the door clip + a **controlled timing sweep** (§9). The 14-clip pilot is out of scope and is listed as a limitation. |
| D5 | Vocabulary — sounds: `dog_bark`, `gunshot`, `handclap`, `bell`; actions: `door_closing`, `person_sitting_down`, `person_waving`. Only `dog_bark`, `gunshot`, `door_closing` get calibrated; the others keep defaults and are flagged `calibrated: false`. |
| D6 | Deliverables: notebooks 01–05 (run, with outputs saved) + `results/` (tables, figures, `summary.md`). |
| D7 | Code lives in this repo on `main`. One task card at a time. Commit messages start with the card ID: `T01: …`, fixes `T01-fix: …`. Always `git pull --rebase` before `git push`. |
| D8 | Python ≥ 3.10, type hints, docstrings. `pytest` tests must run on CPU with **no internet and no model downloads**. Model code is checked in Colab notebooks instead. |
| D9 | Keep code beginner-readable: small functions, clear names, comments on the "why". No frameworks beyond those listed in `requirements.txt`. |

### Deviations from the scope document (state these openly in `results/summary.md`)
1. The server runs in Colab instead of on a laptop; the user still uses it from their own browser.
2. The 30-s door edit is rebuilt from the 9.1-s Wikimedia clip (the original archive is unavailable). Closing starts stay at 7.800 s and 23.800 s. **Corrected 13 Dec:** the first annotation (frame 123) marked the red warning lights, about 1 s before the door panels move; the panels move from frame 152 to 200 (1.600 s, scope: 1.567 s). GT closings are now **7.800–9.400** and **23.800–25.400**. Door opening (diagnostics only): 4.267–6.400 and 20.267–22.400. All results before 13 Dec used the old annotation and are superseded.
3. Added step: sound boundaries can be refined with the audio energy envelope (§4.4). Results are reported **with and without** it.
4. One visual source with many timing edits instead of 6 independent sources → tests timing sensitivity, **not** generalization.
5. The demo page can load prepared sample clips with one click (convenience only).
6. Silence trimming/gating and a motion gate were added after looking at the models' raw scores on validation clips (§4.5).

---

## 2. Repository layout

```
video-moment-search/
├── PLAN.md  WORKFLOW.md  REVIEW.md  README.md  ATTRIBUTION.md     (planner-owned)
├── tasks/T01_data.md … T06_evaluate.md                            (planner-owned)
├── configs/config.yaml          vocabulary, prompts, defaults     (planner-owned)
├── configs/calibration.json     written by notebook 03, committed by planner
├── data/annotations/door_source.json   human-confirmed door frames (committed by planner)
├── vms/                         Python package
│   ├── __init__.py  ffmpeg_utils.py  data_prep.py                          T01
│   ├── types.py  config.py  events.py  refine.py  query.py
│   │   matcher.py  baseline.py  metrics.py  search.py                      T02
│   ├── media.py  models.py  indexer.py                                     T03
│   ├── jobs.py                                                             T04
│   ├── calibrate.py                                                        T05
│   └── evaluate.py                                                         T06
├── app/server.py  app/static/index.html  app.js  style.css                 T04
├── scripts/prepare_data.py (T01)  calibrate.py (T05)  evaluate.py (T06)
├── notebooks/01_prepare_data  02_model_check  03_calibrate  04_evaluate  05_demo  (.ipynb)
├── tests/                       pytest (CPU, offline)
├── requirements.txt  .gitignore  pytest.ini                                T01
└── results/                     final tables/figures (committed at the end)
```
Git-ignored (regenerated in Colab): `data/raw/ data/work/ data/assets/ data/clips/ data/manifest/ cache/ uploads/`.

Default runtime paths (all overridable): repo root `/content/vms`, score cache `/content/vms_cache`, uploads `/content/vms_uploads`.

---

## 3. Time conventions (used everywhere)

- **Playback clock:** seconds from the container start, `t = pts − format.start_time`. All times are Python `float` seconds.
  Never round inside the pipeline. Round only for display in the web page (2 decimals). Seek buttons use the unrounded value.
- **Grid:** `STEP = 0.25`. `t_k = k · STEP` for `k = 0 … K−1`, where `K = floor(duration / STEP + 1e-9) + 1`.
- **Audio window k:** `[t_k − 0.5, t_k + 0.5)` (1.0 s) of 48 kHz mono audio, zero-padded where it falls outside the audio.
- **Video window k:** `[t_k − 1.0, t_k + 1.0)` (2.0 s). Take 8 frames at sample times `τ_i = t_k − 1.0 + (i + 0.5) · 0.25`, `i = 0…7`.
  For each `τ_i` pick the **last frame whose pts ≤ τ_i**; if none, the first frame; never past the last frame. Keep them in time order.
- **Bin k:** `[t_k − STEP/2, t_k + STEP/2]`, clipped to `[0, duration]`.
- Audio and video windows with the same `k` share the same centre → they are "aligned windows".
- **Overlap** of two intervals = `min(end_a, end_b) − max(start_a, start_b)`. Two intervals overlap only if this is **> 0**
  (the later start is strictly earlier than the earlier end). Touching intervals do **not** overlap.

---

## 4. Scores, normalization, events

### 4.1 Raw class scores
- Each class has 1+ text prompts (`configs/config.yaml`). Raw score of class `c` at grid point `k` =
  **mean over the class's prompts of the cosine similarity** between the window embedding and the prompt embedding.
- **CLAP:** `cos = audio_embed · text_embed` (both L2-normalized). Audio fed at 48 kHz; padding mode `repeatpad` (default) or `pad` (config `audio.clap_padding`).
- **X-CLIP:** text features are video-conditioned, so use the **full forward pass** (`XCLIPModel(input_ids, attention_mask, pixel_values)`)
  and compute `cos = logits_per_video / model.logit_scale.exp()`.
  Optional mode `scoring.action_score_mode: softmax` = softmax over **all** action prompts' logits, then sum the probabilities of each class's prompts. Default `cosine`.

### 4.2 Normalization
`n_c[k] = clip((s_c[k] − lo_c) / (hi_c − lo_c), 0, 1)`. `lo/hi` come from `configs/calibration.json` (1st/99th percentile on validation)
or from the default priors in `config.yaml` for uncalibrated classes. `hi ≤ lo` → `ValueError`.

### 4.3 Events
- Bin `k` is **active** if `n_c[k] ≥ θ_c` (each class has its own threshold).
- An **event** = a maximal run of consecutive active bins: `start = max(0, t_first − STEP/2)`, `end = min(duration, t_last + STEP/2)`,
  `score = max n_c over the run`, `event_id = f"{label}-{i:03d}"` numbered in time order from 0. Skip runs where `end ≤ start`.

### 4.4 Optional sound-boundary refinement (flag `search.refine_sound_boundaries`, default `true`)
Applied to **score-derived sound events before matching** (never to supplied events, never to action events).
Uses the clip's audio RMS envelope in dB (10 ms frames, stored in the index):
search region `[start − 0.5, end + 0.5]` (clipped); `peak = max env` there; if `peak < −60 dB` keep the event unchanged;
else threshold `max(peak − 30 dB, −60 dB)` (30 dB = the same audibility rule used to measure the ground truth, §9.3; it was 20 dB until notebook 03 showed that gunshots — a short loud crack plus a long quieter tail — were cut far shorter than their audible length); new `start` = start time of the first frame ≥ threshold, new `end` = end time of the last such frame.
Event id and score stay the same. Baseline results get the same refinement on their sound interval (§7).

### 4.5 Gates (added after notebook 02 — see T07)
Notebook 02 showed two problems on our clean edits:
(1) CLAP gives **digital silence** a *higher* "gunshot" score (0.199) than the gunshot itself (≈ 0.11), and any 1-s window that is mostly
silence is dominated by it; (2) X-CLIP gives **frozen (static) frames** the highest "door closing" score (0.19 vs ≈ 0.17 during the real closing).
Fixes, applied identically to both methods:
- **Silence trimming (index time):** before CLAP, each 1-s window is cropped to its audible part — from the first to the last 10-ms frame
  with RMS ≥ `audio.silence_floor_db` (−50 dBFS). A window with no audible frame is fed unchanged (it is gated anyway).
- **Silence gate (search time):** a sound class's normalized score is set to 0 where the window has no audible frame (`audio_db < silence_floor_db`).
- **Motion gate (search time):** an action class's normalized score is set to 0 where the window's `motion < video.motion_gate`.
  `motion` = mean absolute difference of grayscale pixel values (0–255) between consecutive sampled frames of the window (7 pairs), averaged.
  `motion_gate` is chosen in calibration (val only).
- Normalization stats (§4.2) are computed only over windows that pass the gate.

---

## 5. Query parser (bounded, no fuzzy matching)

1. Lower-case. Replace every character that is not `a–z`, `0–9`, `'` or space with a space. Collapse spaces. Strip.
2. Remove **one** leading command phrase if present (try the longest first): `find me`, `find`, `show me`, `show`, `search for`, `search`, `where is`, `where's`, `locate`, `play`.
3. The text must contain **exactly one** connector word from `while`, `when` (whole word). Split on it → `sound_part`, `action_part`.
   Zero or more than one connector → unsupported.
4. `sound_part`: strip leading `the`/`a`/`an`; strip a leading `sound of` / `noise of` and then articles again; strip one trailing `sound`, `sounds` or `noise`.
5. `action_part`: strip leading `the`/`a`/`an`.
6. Each part must **exactly equal** one alias of a class of the right kind (sound / action). Otherwise unsupported.
7. Unsupported → `ParsedQuery(supported=False, message="Sorry, I can only search for one sound and one visible action joined by 'while' or 'when'.", example=config.example_query)`.

Example: `"Find the gunshot sound while the door closes."` → `gunshot` + `door_closing`, connector `while`.
Both connectors mean the same thing: the events overlap for a positive length of time.

---

## 6. Overlap matcher (main method)

For a query (sound label S, action label A):
- Sound events = events of S (refined if the flag is on). Action events = events of A.
- For each sound event `s`, candidates = action events `v` with `overlap(s, v) > 0`.
- If there are candidates: attach the one with the **greatest overlap**; ties → **earlier `v.start`**; still tied → **smaller `v.event_id`** (string order).
- Results sorted by `(s.start, s.event_id)` — chronological order of the sounds. One result per qualifying sound.
- No results → message `"No match found."`.

---

## 7. Baseline (average-score method)

- For each grid point: `b[k] = (n_S[k] + n_A[k]) / 2` (normalized scores of the queried classes, aligned windows).
- Bin active if `b[k] ≥ θ_base` (`search.baseline_threshold`). Runs of active bins → intervals exactly as in §4.3.
- Each run → one result: sound = `Event("joint-{i:03d}", S, start, end, score=max b)`, action = `Event("joint-{i:03d}", A, same start/end, same score)`,
  `overlap = end − start`. If refinement is on, refine the **sound** interval (§4.4). Chronological order.

---

## 8. Search response (shared by API, calibration and evaluation)

```json
{
  "supported": true,
  "method": "overlap",
  "query": {"text": "Find the gunshot sound while the door closes", "sound": "gunshot", "action": "door_closing", "connector": "while"},
  "results": [
    {"sound":  {"event_id": "gunshot-000", "label": "gunshot", "start": 24.1, "end": 24.62, "score": 0.91},
     "action": {"event_id": "door_closing-001", "label": "door_closing", "start": 23.875, "end": 25.125, "score": 0.83},
     "overlap": 0.52}
  ],
  "message": null
}
```
- No results → `"results": []`, `"message": "No match found."`.
- Unsupported → `{"supported": false, "message": "...", "example": "...", "vocabulary": {"sounds": [display names], "actions": [display names]}}`.
- Times are unrounded floats.

---

## 9. Data (built by notebook 01, all automatic except one 5-minute check)

### 9.1 Sources (Wikimedia Commons, downloaded via `https://commons.wikimedia.org/wiki/Special:FilePath/<title>` with a descriptive User-Agent)

| Key | Commons title | Saved as | Use | License (to confirm automatically via Commons API) |
|---|---|---|---|---|
| door | `R211_Door_Closing.webm` | `data/raw/door_r211.webm` | visual source (9.1 s, 1080×1080, door opens then closes) | CC BY-SA 4.0, Schvaxet |
| gunshots | `Gunshots_8.ogg` | `data/raw/gunshots_8.ogg` | gun_A = shot #1 (val), gun_B = shot #2 (test) | Public domain (aradlaw via pdsounds.org) |
| bark1 | `Barking_of_a_dog.ogg` | `data/raw/barking_of_a_dog.ogg` | bark_A = first bark (val) | Amada44 — license read from API |
| bark2 | `Barking_of_a_dog_2.ogg` | `data/raw/barking_of_a_dog_2.ogg` | bark_B = first bark (test) | Amada44 — license read from API |

If a download fails, the notebook tells the user which file to upload manually into `data/raw/`.

### 9.2 Door edit (`data/clips/test_door_silent.mp4` is also the base for every clip)
- Decode the source at **30 fps, 480×480** (letter-box if not square).
- Human confirms in the source: `closing_start_frame` (first visible closing motion) and `closing_end_frame` (first fully closed frame);
  optionally `opening_start_frame` / `opening_end_frame`. A motion-energy plot and a contact sheet suggest the values.
  Saved as `data/annotations/door_source.json`: `{"fps": 30, "closing_start_frame": a, "closing_end_frame": b, "opening_start_frame": … or null, "opening_end_frame": … or null, "note": "…"}`.
- Build 900 output frames (30.000 s @ 30 fps): copy 1 of the source placed so frame `a` lands on output frame 234 (7.800 s),
  copy 2 so frame `a` lands on output frame 714 (23.800 s). Before copy 1: source frame 0 frozen. Between/after copies: the last source frame frozen.
  Copy 2 is cut at frame 900 if needed.
- Silent AAC audio (48 kHz mono). H.264 `yuv420p`, `+faststart`.
- Ground truth `door_closing` = `[7.800, 7.800 + (b − a)/30]` and `[23.800, 23.800 + (b − a)/30]`
  (user-confirmed annotation, corrected 13 Dec: panels move from frame 152 to 200, so **7.800–9.400** and **23.800–25.400**, 1.600 s; the scope measured 1.567 s). Optional `door_opening` intervals shifted the same way (diagnostics only).

### 9.3 Sound assets
- Decode at 48 kHz mono. Find sound segments with a 10 ms RMS envelope (frames within 30 dB of the file's peak; merge gaps < 0.15 s; drop segments < 0.03 s).
- Cut `[seg.start − 0.02, seg.end + 0.05]`, max 1.0 s, 10 ms fades, peak-normalize to −3 dBFS.
- Record each asset's `onset_offset` (audible onset inside the cut, same 30 dB rule) so a clip's **audible** onset lands exactly on the planned time.

### 9.4 Clips (timing sweep). `onsets` = planned **audible** onsets in seconds

| Split | Assets | Clip suffix → onsets |
|---|---|---|
| val  | `bark_A`, `gun_A` | `pos_08.0` → [8.0] · `pos_24.6` → [24.6] · `two` → [8.3, 24.3] · `neg_12.0` → [12.0] · `neg_27.6` → [27.6] |
| test | `bark_B`, `gun_B` | `doc_overlap` → [24.1] · `doc_wrongtime` → [27.1] · `pos_07.9` → [7.9] · `pos_08.9` → [8.9] · `pos_24.9` → [24.9] · `two` → [8.5, 24.5] · `neg_02.5` → [2.5] · `neg_15.0` → [15.0] · `neg_20.0` → [20.0] |
| test | none | `test_door_silent` (no sound) |

Clip id = `{split}_{asset_id}_{suffix}`, e.g. `test_gun_B_doc_overlap`. Totals: **10 val + 19 test = 29 clips**.
The `doc_overlap` / `doc_wrongtime` pair with `gun_B` is the scope document's paired test.
Sound ground truth is **measured on the final encoded MP4** (decode → envelope → 30 dB rule around each planned onset);
the build fails if a measured onset is more than 0.03 s from the plan.

### 9.5 Queries (generated)
For every clip with a sound (label `L` = its asset's class; other sound `L'`):
1. Main query `L` + `door_closing`: `qtype = positive` if any GT sound overlaps any GT door closing (> 0), expected = those GT sound ids; else `wrong_time`, expected empty.
2. `absent_sound`: `L'` + `door_closing`, expected empty.
3. `absent_action`: `L` + `person_waving`, expected empty (uncalibrated class — reported separately).

For `test_door_silent`: `gunshot` + `door_closing` and `dog_bark` + `door_closing`, both `absent_sound`.
Query texts rotate through phrasings deterministically (connector `while`/`when`; e.g. "the door closes", "the door is closing", "the doors close";
"the gunshot sound", "a gunshot", "the dog bark", "a dog barking") so the parser is exercised.
Expected counts: **val 30 queries, test 56 queries.**

### 9.6 Manifest files (`data/manifest/`, regenerated, not committed)
- `clips.csv`: `clip_id, split, path, source_family, audio_ids, planned_onsets, duration` (lists joined with `;`; `source_family = door_r211`)
- `events.csv`: `clip_id, event_id, label, kind, start, end, method` — `kind` ∈ `sound|action|aux`; ids `gt-snd-{k}`, `gt-door-{k}`, `gt-open-{k}`; `method` ∈ `measured_waveform|frame_annotation`
- `queries.csv`: `query_id, clip_id, split, text, sound_label, action_label, qtype, expected_event_ids`
- `sources.json`, `assets.json`

### 9.7 Splits
val = `_A` assets, test = `_B` assets + `test_door_silent`. Thresholds and all settings are chosen on **val only**, then frozen.
Limitation: the door video itself appears in both splits.

---

## 10. Metrics (exact definitions)

- `tIoU(a, b) = overlap / union`, `overlap = max(0, min(ends) − max(starts))`, `union = len(a) + len(b) − overlap`; `union ≤ 0 → 0`.
- **One-to-one pairing** (per query, threshold 0.5): consider all (prediction, GT) pairs with `tIoU ≥ 0.5`, take them greedily by
  tIoU descending (ties: earlier prediction start, then earlier GT start); each prediction and each GT used at most once.
- **Positive retrieval** = positive queries with ≥ 1 matched pair ÷ all positive queries.
- **False-match rate** = negative queries returning ≥ 1 result ÷ all negative queries. Also per type: `wrong_time`, `absent_sound`, `absent_action`.
- **Instance precision** = matched pairs ÷ all predictions (over **all** queries). **Instance recall** = matched pairs ÷ all GT instances (positive queries).
- **Credited empty (wrong_time only):** result is empty **and** the queried sound was detected (some sound event of that label with tIoU ≥ 0.5 to the GT sound)
  **and** every GT door closing was detected (some `door_closing` event with tIoU ≥ 0.5). Reported as a count and a fraction of wrong-time queries.
- **Recognition accuracy (per class):** events vs GT intervals over all clips of a split, one-to-one at tIoU ≥ 0.5 → precision, recall, F1.
- **Inference time:** per clip — decode, CLAP, X-CLIP, total seconds; device name.

---

## 11. HTTP API (FastAPI; all paths relative; errors as `{"error": "..."}`)

| Method & path | Response |
|---|---|
| `GET /` | the web page (static files, `html=True`) |
| `GET /api/health` | `{"status": "ok", "device": "cuda"\|"cpu", "models_loaded": bool}` |
| `GET /api/vocabulary` | `{"sounds": [{"label","display","calibrated"}], "actions": [...], "connectors": ["while","when"], "example_query": "..."}` |
| `GET /api/samples` | `{"samples": [{"name": "test_gun_B_doc_overlap.mp4", "size": 123}]}` (`[]` if no sample dir) |
| `GET /api/samples/{name}` | the MP4 file; name must match `^[A-Za-z0-9_.-]+\.mp4$` and exist, else 404 |
| `POST /api/videos` (multipart field `file`) | `200 {"video_id", "state"}` · `400` not MP4 / wrong codecs / too long · `413` > 100 MiB |
| `GET /api/videos/{id}/status` | `{"video_id", "state": "queued"\|"processing"\|"ready"\|"error", "progress": 0..1, "stage": str, "error": str\|null}` · `404` |
| `POST /api/videos/{id}/search` body `{"query": str, "method": "overlap"\|"baseline"}` | §8 response · `409` not ready · `404` unknown |

- `video_id` = first 16 hex chars of the SHA-256 of the file bytes (same file → same id → cached index reused).
- Limits: `.mp4` extension, H.264 video + AAC audio streams present, duration ≤ 60.0 s, size ≤ 100 MiB (104 857 600 bytes).
- One indexing worker thread (GPU is shared); models load once in the background at startup.

## 12. Web page behaviour
- Pick a local MP4 (or a sample) → preview immediately from a local object URL → upload → poll status every 0.5 s with a progress bar.
- Search box + button enabled only when the index is `ready`. Optional method selector (overlap default / baseline).
- Each result is a button: `gunshot 24.10–24.62 s · door closing 23.88–25.13 s (overlap 0.52 s)`. Click → `video.currentTime = sound.start` (unrounded) and play.
- Empty results → "No match found." Unsupported → message + the example query (click to fill the box).
- Choosing a new clip clears old results, stops old polling and revokes the old object URL. Every async response carries a
  **generation token**; a response from an older generation is ignored (never moves the player).
- Only relative URLs (`api/...`) so it works behind any proxy path.

## 13. Colab notebooks (thin: each code cell ≤ ~15 lines, logic lives in `vms/`)
Every notebook starts with the same setup cell: set `REPO_URL`, clone into `/content/vms` (or `git pull` if present), `%cd /content/vms`,
`pip install -q -r requirements.txt`, print GPU name. Optional `USE_DRIVE` flag mounts Drive and uses `/content/drive/MyDrive/vms_cache` as cache.
Notebooks 02–05 run `scripts/prepare_data.py all` first if `data/clips/` is missing. `all` downloads the sources itself (fresh runtimes have an empty `data/raw/`) and needs `data/annotations/door_source.json` (see T01).

| Notebook | Purpose | Card |
|---|---|---|
| 01_prepare_data | download, confirm door frames, build clips + manifests | T01 |
| 02_model_check | load models, index one val clip, plot score curves, timings | T03 |
| 03_calibrate | val-only diagnostics + thresholds → `configs/calibration.json` | T05 |
| 04_evaluate | frozen settings on test → `results/` + zip download | T06 |
| 05_demo | start the server, open the page | T04 |

---

## 14. Tasks and schedule (planner updates the Status column)

| Card | What | Depends on | Target (PKT) | Status |
|---|---|---|---|---|
| T01 | Repo skeleton + data prep + notebook 01 | — | Wed 17:30 | ✅ approved, fixes done, notebook 01 run |
| T02 | Core logic: types, config, events, refine, parser, matcher, baseline, metrics, search | T01 | Wed 18:15 | ✅ approved |
| T03 | Media decode + CLAP/X-CLIP scorers + indexer + notebook 02 | T02 | Wed 19:45 | ✅ approved, notebook 02 run |
| T04 | FastAPI server + web page + job runner + notebook 05 | T02, T03 | Thu 00:30 | ✅ approved; notebook 05 next |
| T05 | Calibration (val) + notebook 03 | T01–T03 | Wed 19:30 (moved before T04) | ✅ done; re-run notebook 03 after T07 |
| T07 | Signal fixes: silence trimming/gate, motion gate (PLAN §4.5) | T05 | Wed 22:35 | ✅ approved |
| T06 | Evaluation (test) + results + notebook 04 | T05, T07 | Wed 23:30 | ✅ approved; notebook 04 next |
| T08 | Demo interface: 3-tab page (Try it / How it works / Results), timeline, side-by-side methods, one-click start | T04, T06, T07 | — | shelved; timeline part moved to T19 |
| T09 | Demo-day fixes: calibrated-only queries, tunnel watchdog, sample indexing without re-upload, non-blocking probe, example chips | T04 | Wed 9 Dec 23:30 | ✅ done (fallback branch demo-t09) |
| T18 | Own videos (convert any format, trim to 60 s, silent track), answer key for samples, auto-jump, clearer messages | T09 | — | pushed ba60856, in review |
| T19 | Timeline under the video (scores, events, thresholds, answer key, playhead) — replaces T08's timeline | T18 | — | todo |
| — | Fixes, buffer, demo rehearsal | all | Thu 10 Dec morning | — |

**User manual steps:** M1 create repo (now) · M2 run notebook 01, confirm door frames, send numbers to planner (after T01) ·
M3 run notebook 02, send output summary (after T03) · M4 run notebook 03, send `calibration.json` to planner (after T05) ·
M5 run notebook 04, download results; run notebook 05 and rehearse the demo (after T06).

---

## 15. Limitations (copy into `results/summary.md`)
1. One visual source (R211 door), reused across splits; no claim of generalization to other scenes.
2. Sounds are clean effects mixed onto silence; real recordings with background noise would be harder (especially for boundary refinement).
3. Ground-truth sound boundaries come from an automatic waveform rule, checked visually, not by careful listening per clip.
   The refinement step uses the same −30 dB rule, so on these clean, silent backgrounds the "with refinement" localization is optimistic; the "without refinement" rows show the models' own localization.
4. Only `dog_bark`, `gunshot`, `door_closing` are calibrated; other vocabulary classes use default thresholds.
5. The system estimates timing only; it makes no claim about which event caused the other.
6. The source clip shows the door opening before closing; X-CLIP may confuse opening with closing (measured in notebook 03).
