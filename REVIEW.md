# Review guide

## Severity
- **BLOCKING** — the code does something different from the task card or PLAN.md; a crash or failing test; wrong timing/interval math;
  wrong metric definition; test data used for tuning; a notebook that cannot run top to bottom in Colab; a file deleted or a planner-owned file edited.
- **SHOULD-FIX** — works now but fragile or unclear (missing edge-case test, confusing name, missing error message, slow for no reason).
- **NIT** — style or taste. Keep these to a minimum.

## Checklist for every card
1. **Interfaces:** file names, function names, arguments, return types and JSON keys match the card and PLAN.md exactly.
2. **Time rules (PLAN §3):** float seconds everywhere; no rounding before display; grid `K = floor(d/0.25 + 1e-9) + 1`; windows centred on grid points;
   bins ±0.125 s clipped to `[0, duration]`.
3. **Interval rules:** overlap is strictly `> 0` (touching = no overlap); tie-breaks as PLAN §6; events numbered in time order.
4. **No leakage:** nothing in calibration reads test clips or test queries; evaluation never re-tunes.
5. **Tests:** run on CPU, offline, no model downloads; cover the cases listed in the card; `pytest -q` passes.
6. **Errors:** user-facing messages are clear; no bare `except:` that hides failures; temp files cleaned up on error paths.
7. **Colab:** notebooks are thin, valid JSON, start with the shared setup cell, use paths relative to the repo root, saved without outputs.
8. **Simplicity:** beginner-readable; no extra dependencies beyond `requirements.txt`; no dead code.
9. **Hygiene:** no secrets or tokens; large media not committed; `ATTRIBUTION.md` still correct.
10. **Card-specific "Reviewer focus"** items checked one by one.

## Output format
```
## Review T0X — <one-line summary>
Tests: <N passed, M skipped / failures>

### BLOCKING
1. path/file.py:123 — <what is wrong>. Why: <impact>. Fix: <concrete change>.

### SHOULD-FIX
1. ...

### NIT
1. ...

VERDICT: APPROVE | CHANGES NEEDED
```
Leave a group out if it is empty. Quote PLAN.md section numbers when a finding is about the plan.
