# T20 — "Door opening" as a real, calibrated action

**Branch:** `v2` · **Commit prefix:** `T20:` · **Depends on:** T11, T12 · **Read first:** PLAN_V2.md, PLAN.md §5, §9, `vms/data_prep.py`, `vms/indexer.py`

## Why
Users ask "Find the gunshot when the door opens". The scope vocabulary only has *door closing*, so the app refuses.
We already have the door-opening times from the annotation (4.267–6.400 s and 20.267–22.400 s after the 13 Dec correction, stored as `aux` rows), so we can add it properly:
new clips with sounds during the opening, a calibrated threshold, and evaluation — like every other class.

## Switch (planner adds to `configs/config.yaml` on v2; default = v1 behaviour)
```yaml
door_opening_class: false
classes_v2:
  door_opening:
    kind: action
    display: door opening
    aliases: [door opens, door opening, door is opening, doors open, doors opening, doors are opening]
    prompts: ["sliding train doors opening", "a door opening"]
    norm: {lo: 0.0, hi: 1.0}
    threshold: 0.5
```
When `door_opening_class` is true, `load_config` adds `classes_v2.door_opening` to `classes` (after `door_closing`), so it is parsed,
scored by X-CLIP (it joins the action softmax) and searchable. A prompt that is both a class prompt and a T12 sink prompt counts **only**
as a class prompt (remove it from the sinks). Add the switch to **`video_hash`**.

## Data (`vms/data_prep.py`, `prepare_data.py v2`)
- New clips (variant `opening`), onsets inside the opening intervals:
  test (`gun_B`, `bark_B`): `open1` (opening-1 start + 0.7 ≈ 5.0), `open2` (opening-2 start + 0.7 ≈ 21.0) → 4 clips ·
  val (`gun_A`, `bark_A`): `open1` (opening-1 start + 1.1 ≈ 5.4), `open2` (opening-2 start + 1.1 ≈ 21.4) → 4 clips. Onsets computed from the GT, like T11.
- In the v2 `events.csv`, door-opening rows become `kind = action`, `label = door_opening` (ids `gt-open-k` unchanged).
- Extra queries for **every** clip with a sound: `L` + `door_opening` → `positive` if a GT sound overlaps a GT opening, else `wrong_time`.
  (These are new rows; the v1 and earlier v2 queries are unchanged.) The silent door clip gets `gunshot` + `door_opening` → `absent_sound`.

## Calibration / evaluation
- New experiment in `configs/experiments.yaml`: `full_v2_open` = `full_v2` switches + `door_opening_class: true`.
- When the switch is on, `door_opening` is added to the calibrated classes: its norm (p1/p99 on gated val windows) and threshold
  are searched like `door_closing` (joint loop over both door thresholds is fine; ties → higher).
- Evaluation reports `door_opening` queries as their own rows (per action) in `metrics.csv` and `ablation.csv`.

## Tests (CPU, offline)
Switch off → classes/hashes identical to before; switch on → class present, parser accepts "door opens", sink de-duplication works;
`open_*` specs and opening queries as above; door-opening rows promoted to `action` only in v2 manifests.

## Acceptance
`pytest -q` passes. After T15/T16 with `full_v2_open`: the demo (after the planner merges v2) answers "Find the gunshot when the door opens".

## Hand-back
Summary + pytest result.
