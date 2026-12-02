# T06 — Evaluation on the test split + results (notebook 04)

**Depends on:** T05, T07 (and a committed `configs/calibration.json`) · **Commit prefix:** `T06:` · **Read first:** PLAN.md §1 (deviations), §9, §10, §15

## Goal
Run both methods with the **frozen** settings on the test clips, compute every metric in PLAN §10, make the figures, and write `results/`
(the evaluation deliverable). Notebook 04 is what gets handed in, with outputs.

## Files to create (only these)
`vms/evaluate.py`, `scripts/evaluate.py`, `notebooks/04_evaluate.ipynb`, `tests/test_evaluate.py`.

## vms/evaluate.py
```python
def evaluate(root: str, indexer, cfg: AppConfig, split: str = "test") -> dict[str, pd.DataFrame]
    # 1. load manifest (reuse vms.calibrate.load_manifest / index_split / run_queries)
    # 2. index every clip of the split (cache ok)
    # 3. for method in ["overlap", "baseline"] and refine in [True, False]  (refine=cfg value first):
    #       outcomes = run_queries(...); metrics = compute_query_metrics(outcomes)
    #    → "metrics": one row per (method, refine) with all keys from compute_query_metrics
    #    → "per_query": one row per (method, refine, query_id): qtype, text, predicted intervals, expected intervals, n_results, matched, credited_empty
    # 4. "detection": per class in [dog_bark, gunshot, door_closing] (refine = cfg value): event_detection_metrics over all clips of the split
    #    (dog_bark/gunshot GT only from clips whose asset has that class; door from every clip)
    # 5. "timing": per clip decode_s, clap_s, xclip_s, total_s, device; plus a mean/std summary row
    # 6. "headline": for gun_B and bark_B: the doc_overlap and doc_wrongtime clips → what each method returned
    #    (result intervals or "No match found."), the GT, and whether that is correct
def plot_headline(root, indexes, cfg, out_path: str) -> None
    # 2×1 figure for test_gun_B_doc_overlap and test_gun_B_doc_wrongtime: GATED normalized gunshot and door_closing scores over time
    # (use vms.search.gated_norm_scores from T07),
    # their thresholds as dashed lines, detected events as bars, GT sound and GT closings shaded, returned result marked.
def plot_fmr_by_type(metrics: pd.DataFrame, out_path: str) -> None    # grouped bars: FMR wrong_time / absent_sound / absent_action per method
def write_summary_md(frames: dict, cfg: AppConfig, out_path: str) -> None
    # Sections: Setup (models, device, frozen settings + thresholds from calibration.json, data counts),
    # Headline pair, Main metrics (overlap vs baseline, chosen refine setting first, the other setting below),
    # Recognition accuracy, Inference time, Deviations from the scope (PLAN §1), Limitations (PLAN §15 verbatim),
    # How to reproduce (notebook order). Numbers with 3 decimals; nan shown as "n/a".
def write_results(frames: dict, out_dir: str = "results") -> None
    # metrics.csv, per_query.csv, detection.csv, timing.csv, headline.csv, figures/*.png, summary.md; then results.zip of the folder
```

## scripts/evaluate.py
`python scripts/evaluate.py --root . --out results` (refuses to run if `configs/calibration.json` is missing — print how to create it).

## notebooks/04_evaluate.ipynb (thin)
1. Markdown: what is measured (plain English, 5 bullets mapping to PLAN §10).
2. Setup; build data if missing; check `configs/calibration.json` exists and print it.
3. `evaluate(...)` → display headline table first, then metrics, detection, timing.
4. Show both figures.
5. Display `summary.md` (IPython Markdown).
6. Zip and `google.colab.files.download("results.zip")`.
7. Markdown: "Send the metrics table to the planner chat."

## Tests — tests/test_evaluate.py (CPU, offline)
Synthetic manifest (2–3 clips, a few queries) with a fake indexer returning `VideoIndex` objects with chosen raw scores →
`evaluate` returns every frame with the expected columns; metrics rows = 4 (2 methods × 2 refine); headline rows present when the doc clips exist;
`write_results` creates every file in a tmp dir; `write_summary_md` contains the "Limitations" section and no "nan".

## Acceptance
`pytest -q` passes. In Colab (user): notebook 04 runs in < 15 min on a T4 and downloads `results.zip`.

## Reviewer focus
Uses frozen calibration only (no re-tuning on test); metric definitions match PLAN §10; headline table correct; summary states deviations and limitations.

## Hand-back
Summary + "Run notebook 04, download results.zip, and send the metrics table to the planner."
