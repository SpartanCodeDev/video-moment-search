# T11 — Data v2: boundary clips + noisy copies

**Branch:** `v2` · **Commit prefix:** `T11:` · **Depends on:** T10 and the corrected door annotation (frame 152, merged from main) · **Read first:** PLAN_V2.md §4, PLAN.md §9, `vms/data_prep.py`

## Goal
Add the clips where the two methods *should* disagree (sounds near the end of a closing) and realistic background noise,
without changing any v1 clip, ground truth or query.

## Changes (`vms/data_prep.py`, `scripts/prepare_data.py`)
```python
def boundary_specs(closing_ends: tuple[float, float]) -> list[dict]
    # exactly PLAN_V2 §4 (E1, E2 = closing ends from door_ground_truth; offsets relative to them). Clip id f"{split}_{asset}_{suffix}", e.g. test_gun_B_bnd_after_0.25.
    # Returns dicts like clip_specs() plus "variant": "boundary".
def pink_noise(n_samples: int, sr: int, rms_dbfs: float = -40.0, seed: int = 0) -> np.ndarray
    # FFT method: white noise → scale spectrum by 1/sqrt(f) (f > 0; DC = 0) → inverse FFT → set RMS to rms_dbfs. Deterministic.
def build_noisy_copies(root: str) -> None
    # For every v1 clip (variant clean): decode its audio, add pink_noise(len, 48000, -40, seed=0), clip to [-1, 1],
    # mux_audio over the same video → data/clips/<clip_id>_noisy.mp4 (atomic write).
    # events.csv: copy the clean clip's rows with the new clip_id (same intervals, method "copied_from_clean").
```
- `clip_specs()` stays exactly as in v1 (29 clips). A new `all_clip_specs(root)` = v1 specs (variant `clean`) + `boundary_specs(...)`;
  the noisy copies are added after building.
- Boundary clips are built and measured exactly like v1 clips (same assets, same 0.03-s onset check).
- `clips.csv` and `queries.csv` get a new last column **`variant`** ∈ {clean, boundary, noisy}. v1 rows = `clean`. Readers must not break on it.
- Queries for new clips: the same `generate_queries` rules (PLAN §9.5); the noisy copy of a clip gets the same queries/expected ids as its clean clip
  (expected ids point to the copied rows).
- New subcommand `prepare_data.py v2` = (assumes `all` done) build boundary clips → noisy copies → regenerate queries for everything → verify all.
  `all` itself stays the v1 behaviour.
- Notebook 01: add one cell at the end: `!python scripts/prepare_data.py v2` and print counts per split × variant × qtype.

## Expected counts (assert in the notebook)
Clips: val 10 clean + 8 boundary + 10 noisy = 28; test 19 + 12 + 19 = 50.
Queries: val 30 + 24 + 30 = 84; test 56 + 36 + 56 = 148.

## Tests (CPU, offline)
- `boundary_specs((9.4, 25.4))` → 20 specs, ids/onsets exactly as PLAN_V2 §4 (e.g. test `bnd_late1` = 9.0, `bnd_after_0.25` = 25.65); positives/wrong-time by GT overlap: `bnd_late*`, `bnd_end` positive; `bnd_after_*` wrong_time.
- `pink_noise`: same seed → identical; RMS within 0.1 dB of target; spectrum slope roughly −3 dB/octave (check two octave bands).
- Noisy event rows and queries mirror the clean ones; `variant` column present; old readers (calibrate/evaluate) still work on the new CSVs.
- (ffmpeg) a noisy copy keeps H.264 + AAC, 30.0 s, and its audio differs from the clean clip only by the noise (correlation > 0.99 where the sound is).

## Acceptance
`pytest -q` passes. (User, Colab) notebook 01 on branch v2 runs; counts match.

## Reviewer focus
v1 clips/ground truth/queries byte-for-byte unchanged; boundary onsets from the GT (not hand-typed); noisy GT copied, not re-measured.

## Hand-back
Summary + pytest result + "Run notebook 01 on branch v2 (CPU is fine) and send the planner the counts table."
