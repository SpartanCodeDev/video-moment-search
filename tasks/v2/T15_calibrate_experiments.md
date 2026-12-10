# T15 — Calibrate every v2 experiment on val

**Branch:** `v2` · **Commit prefix:** `T15:` · **Depends on:** T11–T14 · **Read first:** PLAN_V2.md §3, R3, `vms/calibrate.py`

## Goal
One calibration file per experiment, all chosen on the **val** split (now 28 clips / 84 queries incl. boundary and noisy variants).

## Changes
- `configs/experiments.yaml` (writer creates exactly this):
```yaml
experiments:
  v1_frozen:     {retune: false, calibration: configs/calibration.json, switches: {}}
  v1_retuned:    {retune: true,  switches: {}}
  contrast:      {retune: true,  switches: {action_contrast: true}}
  contrast_hyst: {retune: true,  switches: {action_contrast: true, hysteresis: true}}
  full_v2:       {retune: true,  switches: {action_contrast: true, hysteresis: true, sound_backend: ast}}
```
- `vms/calibrate.py`: `calibrate(root, indexer_factory, out_path, switches: dict | None = None)` applies the switches to the config **before**
  diagnostics and threshold search (v1 call without switches = unchanged behaviour). The objective, tie rules and grids stay as in v1
  (plus the T13 ratio loop and the T14 window choice when those switches are on). Objective is computed over **all** val variants together.
- `scripts/calibrate_experiments.py --root . [--only NAME]`: loops over experiments with `retune: true` → `configs/calibration_<name>.json`;
  skips files that already exist unless `--force`. Prints a one-line summary per experiment.
- Notebook `notebooks/06_v2_calibrate.ipynb` (thin): setup (BRANCH v2, `USE_DRIVE = True` recommended), build data incl. `prepare_data.py v2` if missing,
  run the script, show for each experiment: chosen settings, thresholds, val metrics (overlap vs baseline) **per variant**, and the diagnostic tables
  (contrast, sound backend). Last cell prints every new calibration JSON.

## Tests (CPU, offline, synthetic)
- `calibrate(..., switches=None)` gives the same result as before on the existing synthetic test.
- Switches reach the config (hysteresis ratio loop runs only when enabled; backend choice only for ast).
- The script skips existing files and never reads test rows.

## Acceptance
`pytest -q` passes. (User, Colab) notebook 06 finishes (≈ 1 h on a T4 with the split cache) and prints 4 calibration JSONs.

## Reviewer focus
No test leakage; each experiment tuned with the same rules; v1_frozen never re-tuned.

## Hand-back
Summary + pytest result + "Run notebook 06; send the planner the printed JSONs and the per-variant val tables (screenshots are fine)."
