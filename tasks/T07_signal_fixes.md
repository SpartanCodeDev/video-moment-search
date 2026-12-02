# T07 — Signal fixes: silence trimming + silence gate + motion gate

**Depends on:** T05 · **Commit prefix:** `T07:` · **Read first:** PLAN.md §4.5 (new), §4.2, `configs/config.yaml` (new keys `audio.trim_silence`, `audio.silence_floor_db`, `video.motion_gate`)

## Why (from notebook 02, val clips)
- CLAP: on digital silence the **gunshot** score is 0.199, but on the gunshot itself it drops to ≈ 0.11. Windows that are mostly silence get the silence score.
  `dog_bark` behaves better (silence 0.146, bark ≈ 0.198) but has a dip on windows where the bark sits at the edge.
- X-CLIP: the frozen first frame (0–3.7 s) gets the highest `door_closing` score (0.19); real closings get ≈ 0.16–0.17; the opening gets about the same.
- With raw thresholds, gunshot detection is inverted and door events fire on static frames. Calibration cannot fix that.

## Goal
Change only what PLAN §4.5 describes. Both methods (overlap and baseline) must use the same gated scores. Old cached indexes must still load.

## Changes (keep every existing name/signature; add only what is listed)

### vms/config.py
- `AppConfig` gets `trim_silence: bool`, `silence_floor_db: float`, `motion_gate: float` (from `audio.trim_silence`, `audio.silence_floor_db`, `video.motion_gate`).
- `calibration.json` may override top-level `motion_gate` (and `silence_floor_db` if present). `write_calibration` writes `motion_gate`.

### vms/types.py — `VideoIndex`
- New fields (default empty list): `audio_db: list[float]` (per grid point: max 10-ms frame RMS dB inside the 1-s audio window;
  `-200.0` if the window has no samples) and `motion: list[float]` (per grid point, PLAN §4.5).
- `from_dict` must accept old JSON without these keys (→ empty lists → no gating).

### vms/media.py
```python
def trim_to_audible(window: np.ndarray, sr: int, floor_db: float, frame: float = 0.01) -> np.ndarray
    # 10-ms frames; keep samples from the first to the end of the last frame with RMS dB >= floor_db.
    # No audible frame → return the window unchanged.
def window_motion(frames: list[np.ndarray]) -> float
    # grayscale = mean over RGB (float32); mean |g[i+1] - g[i]| over pixels, averaged over the len-1 pairs; 0.0 for < 2 frames
```

### vms/indexer.py — `index_video`
- `audio_db[k]` from `env_db` frames inside `[t_k - audio_window/2, t_k + audio_window/2)`.
- If `cfg.trim_silence`: pass `media.trim_to_audible(window, sr, cfg.silence_floor_db)` to CLAP instead of the raw window.
- `motion[k] = media.window_motion(<the 8 frames of window k>)`.
- `config_hash()` additionally includes `trim_silence` and `silence_floor_db` (they change CLAP input). **Not** `motion_gate` (search-time only).

### vms/search.py
```python
def gated_norm_scores(index: VideoIndex, label: str, cfg: AppConfig) -> np.ndarray
    # normalize(raw, norm_lo, norm_hi) (PLAN §4.2), then:
    #   sound class and index.audio_db non-empty → 0.0 where audio_db < cfg.silence_floor_db
    #   action class and index.motion non-empty  → 0.0 where motion < cfg.motion_gate
```
- Replace every use of `_normalized` with `gated_norm_scores` (score-derived events **and** the baseline's two arrays). Remove `_normalized`.

### vms/calibrate.py
- `_audio_windows` applies `trim_to_audible` when `cfg.trim_silence` (so the CLAP padding diagnostic sees the same input as the indexer).
- `norm_stats(indexes, label, cfg)` (add the `cfg` argument; update callers): percentiles only over windows that pass the gate for that class
  (sound: `audio_db >= silence_floor_db`; action: `motion >= motion_gate`). Fewer than 10 such values → use all values.
- All AUCs in the diagnostics treat gated windows as the **lowest** score (set them to `-inf` before `auc`).
  Door/action diagnostics need `motion` per grid point: take it from the val index of the same clip (all val clips share the video).
- New diagnostic, run **first** (default prompts, from the val indexes):
```python
def diag_motion_gate(indexes: dict[str, VideoIndex], events: pd.DataFrame, cfg,
                     candidates=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0)) -> pd.DataFrame
    # one val clip is enough (same video). Per candidate: door_closing AUC (closing bins vs all other bins, gated → lowest),
    # share of closing bins kept, share of other bins kept, and share of OPENING bins kept (aux events), so we can see opening confusion.
```
  Choose the candidate with the highest AUC (ties → the smaller gate), set it on the cfg, then run the other diagnostics with it.
  Add it to the returned dict as `"motion_gate"` and to `settings`.
- Also add to the returned dict a small table `"gate_stats"`: rows = (class in CALIBRATED) × (val clip group: `gun` clips / `bark` clips),
  columns = min/median/max of raw scores **inside gated-in windows** (helps the planner check the fix worked).

### notebooks/02_model_check.ipynb
- In the plot cell, add a second y-axis with `motion` (grey, thin) and shade windows where `audio_db >= silence_floor_db` very lightly.
  Keep it thin; no other changes.

### notebooks/03_calibrate.ipynb
- Show `result["motion_gate"]` and `result["gate_stats"]` before the other diagnostics; print the chosen gate. Nothing else changes.

## Tests (CPU, offline)
- `trim_to_audible`: silence + 0.2-s burst inside a 1-s window → length ≈ 0.2 s (±0.01) starting at the burst; all-silent → unchanged.
- `window_motion`: 8 identical frames → 0.0; frames with a moving white square → > 0.
- Indexer with fake scorers: CLAP receives trimmed windows (spy on lengths: partial windows shorter than 1 s, fully silent windows 48000 samples);
  `audio_db` and `motion` have one value per grid point; config hash changes when `trim_silence` changes but not when `motion_gate` changes.
- `gated_norm_scores`: zeros exactly where the gates say; no gating for an index without `audio_db`/`motion` (old cache).
- Search: on a synthetic index whose static/silent windows have the highest raw scores, no event is produced inside gated windows,
  for both methods.
- `norm_stats` ignores gated windows; `diag_motion_gate` on synthetic data picks the expected candidate.
- All earlier tests still pass (update calls to `norm_stats`).

## Acceptance
`pytest -q` passes. In Colab (user): notebook 03 re-run shows, in `gate_stats`, gunshot scores inside audible windows that are higher on
gun clips than on bark clips, and the motion-gate table shows the frozen 0–3.7 s segment removed.

## Reviewer focus
Same gated scores in both methods; gates never applied to supplied events; old caches still load; config hash rules; no test-split data in calibration.

## Hand-back
Summary + test result + "Re-run notebook 03 (it re-indexes val because the hash changed) and send the planner the motion-gate table, gate_stats,
the chosen settings line, the val metrics and the calibration JSON."
