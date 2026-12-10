# T16 — Evaluate every experiment on test + v2 report

**Branch:** `v2` · **Commit prefix:** `T16:` · **Depends on:** T15 and the committed `configs/calibration_<name>.json` files · **Read first:** PLAN_V2.md §3, PLAN.md §10, `vms/evaluate.py`

## Goal
One fair comparison table: every experiment × both methods × refinement on/off × tIoU 0.5 and 0.3 × variant (clean / boundary / noisy / all).
Frozen calibrations only (R3). Results go to `results_v2/` (v1 `results/` untouched).

## Changes
- `vms/evaluate.py`: `evaluate(root, indexer, cfg, split="test", tious=(0.5, 0.3), variants=None)` — v1 call unchanged; adds columns
  `tiou` and `variant` to `metrics` and `per_query`, and `tiou` to `detection`.
- `scripts/evaluate_experiments.py --root . --out results_v2`: for each experiment in `configs/experiments.yaml`, load its calibration
  (`v1_frozen` → `configs/calibration.json`; others → `configs/calibration_<name>.json`; missing → stop with a clear message),
  apply its switches, run `evaluate`, add an `experiment` column, concatenate.
- Outputs in `results_v2/`: `metrics.csv`, `per_query.csv`, `detection.csv`, `timing.csv`, `headline.csv` (doc pair per experiment), and
  `ablation.csv` = for refine **off** first, then on: rows = experiment, columns = (overlap, baseline) × (positive retrieval, FMR, FMR wrong-time,
  FMR absent-sound, F1) at tIoU 0.5 and 0.3, variant = all; plus the same per variant.
- Figures: `door_events.png` (door GT vs detected door events on `test_door_silent`, one row per experiment),
  `ablation_fmr.png` (FMR per experiment and method), `headline_<experiment>.png` (as v1 `plot_headline`).
- `summary_v2.md` (generated): setup, experiment definitions, the ablation table (**refinement off first**), per-variant tables, detection,
  timing, and the v1 limitations that still apply. No interpretation — the planner writes `FINDINGS_v2.md` from these files.
- Notebook `notebooks/07_v2_evaluate.ipynb` (thin): setup (BRANCH v2), data if missing, run the script, show `ablation.csv`, figures, `summary_v2.md`,
  zip `results_v2/` and download it.

## Tests (CPU, offline, synthetic manifest + fake indexer)
- v1 `evaluate(...)` call returns the same frames as before (no new columns unless asked).
- Experiment loop applies switches and calibrations; missing calibration → clear error.
- `ablation.csv` has one row per experiment, refine-off section first; tIoU 0.3 metrics ≥ tIoU 0.5 metrics on the same outcomes.

## Acceptance
`pytest -q` passes. (User, Colab) notebook 07 finishes (≈ 1 h on a T4) and downloads `results_v2.zip`.

## Reviewer focus
Frozen calibrations only; same queries for every experiment; tables state refinement on/off and tIoU clearly.

## Hand-back
Summary + pytest result + "Run notebook 07; upload results_v2.zip to the planner chat."
