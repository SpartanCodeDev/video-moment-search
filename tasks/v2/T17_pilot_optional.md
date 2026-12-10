# T17 — (Optional) Small generalization pilot with new scenes

**Branch:** `v2` · **Commit prefix:** `T17:` · **Depends on:** T16 · **Needs people:** 2–3 hours of the team's time to find or film videos and check annotations.

## Goal
Answer "does it work on other scenes?" with a few **new** videos, using the **frozen best experiment** (no re-tuning on these clips).

## People do (before the writer starts)
- Find or film 3–6 short videos (≤ 30 s) with a clearly visible **door closing** (different doors, places, lighting).
  Phone videos are fine. Sources other than your own must allow reuse (e.g. Wikimedia Commons CC licences) — record the link and licence.
- Put them in a shared Drive folder and send the planner the list (file name, source, licence).

## Writer builds
- `scripts/prepare_pilot.py`: for each pilot video: convert to the v1 format (H.264/AAC, 30 fps, 480 px), show a motion plot + contact sheet
  (reuse the door helpers from T01) so a person can confirm closing start/end frames; save `data/annotations/pilot_<name>.json`.
- Mix the **test** sound assets (`gun_B`, `bark_B`) at 2 positions per video (one during the confirmed closing, one ≥ 1 s after it),
  measure ground truth exactly as v1, write rows with split `pilot`, variant `pilot`.
- `scripts/evaluate_experiments.py --split pilot --only <best>`: evaluate the frozen best experiment (and `v1_frozen`) on the pilot.
- Notebook `08_pilot.ipynb`: annotation cells for the people + the evaluation table.

## Rules
No setting is changed after looking at pilot results. Report every pilot clip, including failures.

## Hand-back
Summary + pytest result + "Run notebook 08; send the planner the pilot table."
