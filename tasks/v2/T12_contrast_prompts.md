# T12 — Contrast prompts for actions ("nothing moves", "doors opening")

**Branch:** `v2` · **Commit prefix:** `T12:` · **Depends on:** T10 · **Read first:** PLAN_V2.md §2, PLAN.md §4.1, `vms/models.py`, `vms/indexer.py`, `vms/calibrate.py`

## Why
Action scores in `softmax` mode are a softmax over only the 3 action classes, so the probability always lands on one of them:
on the door video "person waving" fires, and the door's opening is taken for a closing. Adding **sink prompts** gives the probability somewhere else to go.

## Config (planner adds to `configs/config.yaml` on v2 — writer reads it)
```yaml
scoring:
  action_contrast: false                     # switch; false = v1 behaviour
  background_prompts: ["a still scene where nothing moves", "an empty place with no people"]
  contrast_prompts:
    door_closing: ["sliding train doors opening", "a door opening"]
```
`AppConfig` gets `action_contrast: bool`, `background_prompts: list[str]`, `contrast_prompts: dict[str, list[str]]`.
`calibration.json` may override `action_contrast`.

## Changes
- `vms/models.py`:
```python
def softmax_class_scores(logits, texts, prompts_by_class, sink_prompts: list[str] | None = None) -> dict[str, np.ndarray]
    # softmax over ALL columns (class prompts + sink prompts); class score = sum of its own prompt columns. sink_prompts=None → v1 behaviour.
```
- `vms/indexer.py`: when `action_contrast` is on, X-CLIP texts = action prompts + background prompts + every contrast prompt (de-duplicated);
  in `softmax` mode pass them as sinks. In `cosine` mode: class score = mean cosine of its prompts **minus** the max cosine over sinks
  (still a single number per window). Add `action_contrast` + the sink prompts to **`video_hash`** (T10).
- `vms/calibrate.py`: new diagnostic `diag_contrast(xclip, clip_path, closing, opening, motion, cfg) -> pd.DataFrame` on one val clip:
  rows = contrast off / on; columns = door AUC (closing vs rest, gated), mean door score during opening, mean `person_waving` score in moving windows.
  When the experiment has `action_contrast: true` it is simply used (no automatic choice) — the table is for the report.
- Notebook 03: show the `contrast` table.

## Tests (CPU, offline)
- `softmax_class_scores` with sinks: real-class scores sum < 1; a dominant sink pushes all class scores near 0; `sink_prompts=None` equals the v1 output exactly.
- Indexer with a fake X-CLIP: texts include sinks only when the switch is on; `video_hash` changes with the switch, `audio_hash` does not.
- All earlier tests pass.

## Acceptance
`pytest -q` passes. Planner checks the `contrast` table in the T15 calibration run.

## Reviewer focus
Switch off = identical numbers; sinks never become searchable classes; hash placement.

## Hand-back
Summary + pytest result. Nothing to run in Colab yet.
