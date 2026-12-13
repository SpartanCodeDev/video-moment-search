# Video Moment Search — Improvement Plan (v2)

> **Owner: PLANNER chat.** Writer and reviewer read this file before every v2 task and never edit it.
> Version 1 · 10 Dec 2026 · Lives on the **`v2` branch only**. `main` is the demo version and is not touched until the planner merges v2.

---

## 0. In plain words
The demo version works, but the evaluation showed five weaknesses (`results/FINDINGS.md`):
1. The door detector only finds the **start** of each closing, so the overlap rule misses sounds late in the closing.
2. The video model cannot tell **opening** from **closing**, and with nothing to match it says "person waving".
3. 1-second audio windows are too coarse for a 0.3-s gunshot; we lean on an energy "refinement" trick.
4. The test set has no cases where the two methods *should* disagree, and no background noise.
5. One door video only, so we cannot claim it works on other scenes.

v2 adds one fix per weakness, each behind a **switch** that is **off by default** (so with all switches off, v2 behaves exactly like v1),
then measures every step on the same clips: **v1 → +contrast prompts → +hysteresis → +AST sound model**.

## 1. Rules for v2 (in addition to PLAN.md)
| # | Rule |
|---|---|
| R1 | Work only on the **`v2` branch**. Commit prefix = card ID (`T10: …`). `git pull --rebase origin v2` before `git push origin v2`. Never push to `main`. |
| R2 | Every new behaviour has a config switch whose **default reproduces v1 exactly**. All v1 tests must still pass unchanged. |
| R3 | Same scientific protocol: settings are chosen on **val only**, then frozen; **test is run once per experiment**. New clips are defined before any v2 result is seen. |
| R4 | v1 results stay where they are (`results/`, `configs/calibration.json`). v2 writes to `results_v2/` and `configs/calibration_<experiment>.json`. |
| R5 | No new Python packages. The AST model comes from `transformers` (already installed). |
| R6 | Notebooks get a `BRANCH` variable in the setup cell (default `"v2"` on this branch) so Colab runs the right code. |

## 2. Improvements and cards
| Card | Weakness | Change | Switch (default = v1) |
|---|---|---|---|
| **T10** | infrastructure | `BRANCH` in notebooks; index cache split into an **audio part** and a **video part** so changing one model does not re-run the other | — |
| **T11** | 4 (test set) | New clips: **boundary clips** (sounds late in a closing, at its end, and 0.25/0.5/1.0 s after it) and **noisy copies** of every v1 clip (pink noise at −40 dBFS); `variant` column | — (data only) |
| **T12** | 2 (opening / waving) | **Contrast prompts** in the action softmax: "nothing moves" and "doors opening" act as sinks | `scoring.action_contrast: false` |
| **T13** | 1 (door edges) | **Hysteresis**: start an event at θ, keep it going while ≥ θ_low = ratio·θ; minimum event length | `hysteresis.enabled: false` |
| **T14** | 3 (sound timing) | **AST** (AudioSet-trained sound classifier) as an alternative to CLAP, optional 0.5-s windows | `models.sound_backend: clap` |
| **T15** | — | Calibrate every experiment on val (incl. new val clips) | — |
| **T16** | — | Evaluate every experiment on test; tIoU 0.5 **and** 0.3; per variant (clean / boundary / noisy); **no-refinement rows first** | — |
| **T17** | 5 (one scene) | *Optional, needs people:* a small pilot with new videos found or filmed by the team | — |
| **T20** | users ask "when the door opens" | **Door opening** as a calibrated action (new clips with sounds during openings; extra queries) | `door_opening_class: false` |

Order: T10 → T11 → T12 → T13 → T14 → **T20** → T15 → T16 (→ T17). Before T15 the planner merges `main` (app fixes T18/T19) into `v2`. T12–T14 are independent of each other; keep the order for simple reviews.

## 3. Experiments (defined now, before any v2 result — R3)
| Name | Switches | Calibration |
|---|---|---|
| `v1_frozen` | all off | the existing `configs/calibration.json`, **not** re-tuned (the submitted system) |
| `v1_retuned` | all off | re-tuned on the new val (isolates the effect of the bigger val set) |
| `contrast` | action_contrast | tuned |
| `contrast_hyst` | action_contrast + hysteresis | tuned |
| `full_v2` | action_contrast + hysteresis + sound_backend = ast | tuned |
| `full_v2_open` | full_v2 + door_opening_class (adds the action "door opening") | tuned |
Each experiment is evaluated with both methods (overlap, baseline) and refinement on/off, so every comparison stays fair.

## 4. Data v2 (T11)
- Door ground truth (**corrected 13 Dec**, see PLAN.md §9.2): closings 7.800–9.400 and 23.800–25.400 s; openings 4.267–6.400 and 20.267–22.400 s.
- **Boundary clips** (one sound each). Onsets are computed from the closing ends E1, E2 read from the door ground truth (E1 = 9.400, E2 = 25.400 today),
  and clip suffixes are relative, so they stay correct if the annotation changes:
  - test (`bark_B`, `gun_B`): `bnd_late1` (E1 − 0.4), `bnd_late2` (E2 − 0.7), `bnd_end` (E2 − 0.25), `bnd_after_0.25` (E2 + 0.25), `bnd_after_0.5` (E2 + 0.5), `bnd_after_1.0` (E2 + 1.0) → 12 clips
  - val (`bark_A`, `gun_A`): `bnd_late2` (E2 − 0.6), `bnd_end` (E2 − 0.15), `bnd_after_0.35` (E2 + 0.35), `bnd_after_0.75` (E2 + 0.75) → 8 clips
- **Noisy copies:** every v1 clip (29) + `_noisy`, deterministic pink noise (seed 0) at −40 dBFS RMS added to the whole audio track; ground truth copied from the clean clip.
- Totals: val 10 + 8 + 10 = 28 clips; test 19 + 12 + 19 = 50 clips. Queries generated with the v1 rules (PLAN §9.5).

## 5. Compute plan (Colab)
Indexing ≈ 15 s per clip on a T4. With the split cache (T10) a switch re-runs only the model it changes.
Calibration of 4 experiments ≈ 1 h; evaluation of 5 experiments ≈ 1 h. Use `USE_DRIVE = True` so the cache survives disconnects.
If one account runs out of GPU, a teammate's account can continue: the cache on Drive can be shared as a folder.

## 6. User steps (summary)
After each card: reviewer approves → user runs the notebook the card names → sends the planner what the hand-back lists.
At the end the planner writes `results_v2/FINDINGS_v2.md`; **only if v2 is better and the user agrees**, the planner merges v2 into `main`
(and the demo then uses the best experiment's calibration).

## 7. Status (planner updates)
| Card | Status |
|---|---|
| T10 | next |
| T11 | todo |
| T12 | todo |
| T13 | todo |
| T14 | todo |
| T15 | todo |
| T16 | todo |
| T20 | todo (after T14) |
| T17 | optional |
