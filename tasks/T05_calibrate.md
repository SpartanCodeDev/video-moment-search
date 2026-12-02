# T05 — Calibration on the validation split (notebook 03)

**Depends on:** T01–T03 · **Commit prefix:** `T05:` · **Read first:** PLAN.md §4, §7, §9.7, §10, §15 item 6

## Goal
Using **val clips only**: run three quick diagnostics, pick the settings, compute normalization stats, search thresholds for the overlap method,
pick the baseline threshold at a comparable positive-retrieval rate, and write `configs/calibration.json`.

## Files to create (only these)
`vms/calibrate.py`, `scripts/calibrate.py`, `notebooks/03_calibrate.ipynb`, `tests/test_calibrate.py`.

## vms/calibrate.py
```python
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)     # 19 values
CALIBRATED = ["dog_bark", "gunshot", "door_closing"]

def load_manifest(root: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]       # clips, events, queries
def index_split(indexer, clips: pd.DataFrame, split: str, root: str) -> dict[str, VideoIndex]   # clip_id -> index (cache used)
def bin_mask(grid, intervals: list[tuple[float, float]], step: float) -> np.ndarray[bool]       # bin overlaps any interval (> 0)
def auc(pos: np.ndarray, neg: np.ndarray) -> float               # Mann-Whitney U / (n_pos * n_neg), ties count 0.5; nan if a side is empty

# --- diagnostics (val only) ---
def diag_door_prompts(xclip, clip_path: str, prompt_sets: dict[str, list[str]], contrast: list[str],
                      closing: list[tuple], opening: list[tuple], cfg) -> pd.DataFrame
    # One X-CLIP pass over the clip with the union of all prompts (+ contrast). For each prompt set (mean of its cosine columns):
    # mean score during closing bins, during opening bins (nan if not annotated), stationary bins (neither), and
    # AUC(closing bins vs all other bins). Also report the contrast prompt's mean during closing vs opening.
def diag_clap_padding(make_clap: Callable[[str], ClapScorer], clip_paths: dict[str, str], events: pd.DataFrame, cfg) -> pd.DataFrame
    # make_clap(padding) returns a ClapScorer (reuse one loaded model if you can; only the padding argument differs).
    # For "repeatpad" and "pad": decode each val clip's audio (vms.media.decode_audio), build the grid windows, CLAP class scores;
    # per sound class AUC(bins overlapping that class's GT sound vs other bins) pooled over the val clips of that class.
def diag_action_mode(xclip, clip_path: str, closing: list[tuple], cfg) -> pd.DataFrame
    # door_closing AUC with cosine vs softmax (over all action prompts), on one val clip (all clips share the same video).
def choose_settings(door_df, clap_df, mode_df) -> dict
    # best door prompt set = highest AUC (ties → "default"); clap_padding = higher mean AUC (ties → "repeatpad");
    # action_score_mode = higher AUC (ties → "cosine"). Returns {"door_prompts": [...], "clap_padding": ..., "action_score_mode": ...}

# --- thresholds ---
def norm_stats(indexes: dict[str, VideoIndex], label: str) -> tuple[float, float]     # (p1, p99) of raw scores over all val clips; widen if equal
def run_queries(indexes, queries: pd.DataFrame, events: pd.DataFrame, cfg, method: str) -> list[QueryOutcome]
    # vms.search.search per query; predicted = result sound intervals; expected from expected_event_ids;
    # for wrong_time queries also fill sound_detected / action_detected (PLAN §10) using vms.search.class_events.
def objective(m: dict) -> tuple
    # (positive_retrieval - false_match_rate, instance_f1) — compared lexicographically; nan counts as -inf
def search_thresholds(indexes, queries, events, cfg) -> tuple[AppConfig, pd.DataFrame]
    # For each θ_door in THRESHOLD_GRID: for each calibrated sound class, the best θ_sound using only that class's queries
    # (queries whose sound_label is that class); total = sum of the per-class objectives' first element.
    # Pick θ_door with the best total (ties → higher θ_door). Run this for refine on AND off; keep the better (ties → on).
    # Return the tuned cfg and a table of the top 10 combinations.
def choose_baseline_threshold(indexes, queries, events, cfg, target_pr: float) -> tuple[float, pd.DataFrame]
    # θ_base in THRESHOLD_GRID whose val positive retrieval is closest to target_pr (the overlap method's val PR);
    # ties → lower false-match rate → higher θ.
def write_calibration(path: str, cfg: AppConfig, settings: dict, val_summary: dict) -> dict   # schema in tasks/T02 (calibration.json)
def calibrate(root: str, indexer_factory, out_path: str = "configs/calibration.json") -> dict
    # Full pipeline: diagnostics → settings → (re-)index val with the chosen settings → norm stats for the 3 calibrated classes →
    # threshold search → baseline threshold → val metrics for both methods → write_calibration. Returns a dict of DataFrames for the notebook.
```
Notes:
- Changing `clap_padding`, `action_score_mode` or prompts changes the indexer's config hash → val clips are re-indexed automatically. That is expected.
- Never touch test clips or test queries anywhere in this module.
- `val_summary` in the JSON = val metrics for overlap and baseline + the chosen thresholds + the three diagnostic tables as lists of records.

## scripts/calibrate.py
`python scripts/calibrate.py --root . --out configs/calibration.json` → runs `calibrate()` and prints the summary.

## notebooks/03_calibrate.ipynb (thin)
1. Markdown: what calibration is, in 4 plain sentences ("we choose settings on practice clips, then freeze them before testing").
2. Setup; build data if missing.
3. Diagnostics tables (door prompts incl. the "swinging door" set, CLAP padding, action mode) + one plot: door score over time for each prompt set with closing/opening shaded.
4. Chosen settings.
5. Threshold search table (top 10) + chosen thresholds + val metrics for both methods.
6. Write `configs/calibration.json`; print it.
7. Markdown: "Copy the printed JSON and send it to the planner chat so it gets committed (frozen)."

## Tests — tests/test_calibrate.py (CPU, offline, synthetic VideoIndex objects, no models)
`auc` (perfect separation = 1, reversed = 0, ties = 0.5, empty → nan); `bin_mask` edges (touching = not inside);
`norm_stats` on known arrays; `search_thresholds` on 2 tiny synthetic clips where the right thresholds are obvious → finds them;
`choose_baseline_threshold` picks the PR-closest θ; `write_calibration` output loads back through `load_config` and marks the 3 classes calibrated;
`run_queries` never reads rows with split == "test" (assert by passing a mixed queries frame and checking the outcome ids).

## Acceptance
`pytest -q` passes. In Colab (user): notebook 03 finishes in < 15 min on a T4 and prints `calibration.json`.

## Reviewer focus
No test-split leakage; objective and tie rules exactly as written; normalization uses val only; re-indexing after setting changes; JSON schema matches T02 loader.

## Hand-back
Summary + "Run notebook 03, send the printed calibration JSON to the planner."
