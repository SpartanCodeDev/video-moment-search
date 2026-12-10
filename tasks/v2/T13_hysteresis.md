# T13 — Hysteresis events + minimum event length

**Branch:** `v2` · **Commit prefix:** `T13:` · **Depends on:** T10 · **Read first:** PLAN.md §4.3, §7, `vms/events.py`, `vms/search.py`, `vms/calibrate.py`

## Why
The detected door event stops ~1.5 s before the door is closed (23.38–24.88 vs 23.80–26.37): the score dips below the threshold mid-closing.
Hysteresis starts an event at the threshold θ but keeps it going while the score stays above a lower level θ_low.

## Config (planner adds on v2)
```yaml
hysteresis:
  enabled: false              # switch; false = v1 behaviour
  low_ratio: {door_closing: 1.0}   # θ_low = low_ratio × θ (chosen in calibration when enabled); missing class → 1.0
  baseline_low_ratio: 1.0
  min_event_bins: 1           # events shorter than this many bins are dropped
```

## Changes
- `vms/events.py`:
```python
def scores_to_events_hysteresis(norm_scores, grid, high: float, low: float, label: str, step: float, duration: float,
                                min_bins: int = 1) -> list[Event]
    # A run = maximal block of consecutive bins with score >= low that CONTAINS at least one bin >= high.
    # start/end/score/event_id exactly as PLAN §4.3 (score = max over the run). Drop runs with fewer than min_bins bins.
    # low == high and min_bins == 1 → identical to scores_to_events (test this).
```
- `vms/search.py`: when `hysteresis.enabled`, `class_events` uses it for **action** classes (sounds keep the v1 rule — refinement handles their edges),
  and `baseline_search` uses it for the joint score with `baseline_low_ratio`. Supplied events untouched.
- `vms/calibrate.py` (only when enabled): the threshold search adds an outer loop over door `low_ratio` ∈ {1.0, 0.75, 0.5};
  baseline gets its own `baseline_low_ratio` ∈ {1.0, 0.75, 0.5} chosen with the existing rule (closest val PR, then lower FMR).
  Write both into `calibration.json`. Ties → larger ratio (more conservative).
- Hysteresis is a search-time setting: **not** part of any index hash.

## Tests (CPU, offline)
- Equivalence with `scores_to_events` when low == high (random arrays, 50 seeds).
- A dip below θ but above θ_low keeps one event; a dip below θ_low splits it; a block that never reaches θ makes no event; `min_bins` drops short runs.
- Search with the switch off returns exactly the v1 results on the existing search tests.
- Calibration loop on synthetic data picks the ratio that joins a split event.

## Acceptance
`pytest -q` passes.

## Reviewer focus
Exact v1 equivalence when off; baseline treated the same way; ratios chosen on val only.

## Hand-back
Summary + pytest result. Nothing to run in Colab yet.
