# T10 — v2 setup: BRANCH in notebooks + index cache split by modality

**Branch:** `v2` (never `main`) · **Commit prefix:** `T10:` · **Read first:** PLAN_V2.md §1, PLAN.md §4, `vms/indexer.py`, `vms/types.py`

## Goal
(1) Colab notebooks run the `v2` code. (2) Changing a sound setting re-runs only the audio model, changing an action setting re-runs only the video model.
No behaviour change: same scores, same results.

## 1. Notebooks (all of 01–05)
In the shared setup cell, add `BRANCH = "v2"` under `REPO_URL` and replace the clone/pull lines with:
```python
if os.path.isdir("/content/vms/.git"):
    !git -C /content/vms fetch -q origin {BRANCH} && git -C /content/vms checkout -q {BRANCH} && git -C /content/vms pull -q origin {BRANCH}
else:
    !git clone -q -b {BRANCH} {REPO_URL} /content/vms
```
Nothing else in the notebooks changes. (When the planner merges v2 into main, `BRANCH` becomes `"main"`.)

## 2. Split cache (`vms/indexer.py`)
```python
def audio_hash(self) -> str   # sha256[:12] of: grid params, sample_rate, sound backend + its settings (today: clap model, clap_padding,
                              # trim_silence, silence_floor_db), and every SOUND class's prompts
def video_hash(self) -> str   # sha256[:12] of: grid params, xclip model, video_frames, action_score_mode, every ACTION class's prompts
                              # (+ later cards add their switches to the right hash)
def config_hash(self) -> str  # keep the name: now returns f"{audio_hash}-{video_hash}"
```
- Cache files: `{cache_dir}/{video_id}_a_{audio_hash}.json` (sound raw scores, `audio_db`, `env_db`, audio timings, duration, grid)
  and `{cache_dir}/{video_id}_v_{video_hash}.json` (action raw scores, `motion`, video timings).
- `index_video`: probe/validate as now; **load each part from cache if present, otherwise compute only that part** (decode only what is needed);
  merge into one `VideoIndex` exactly as today (same fields). Write each part atomically.
- `load_cached(video_id)`: returns a merged index only if **both** parts exist. Old single-file caches are simply ignored.
- Later cards add their switches to `audio_hash` / `video_hash` — leave a comment saying so.

## Tests (CPU, offline, fake scorers)
- Indexing twice: second call uses no scorer.
- Change a sound prompt → only the CLAP fake is called again; change an action prompt → only the X-CLIP fake; change a threshold → neither.
- Merged index equals the index built without cache (same raw scores, audio_db, motion).
- All v1 tests pass unchanged.

## Acceptance
`pytest -q` passes. (User, Colab) notebook 02 on branch v2 shows the same scores and timings as before.

## Reviewer focus
Hash contents (nothing affecting a part may be missing from its hash), atomic writes, old caches ignored safely, no change in numbers.

## Hand-back
Summary + pytest result + "Run notebook 02 (branch v2) and check the score table looks like before."
