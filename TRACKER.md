# Project tracker (planner-owned)

The planner updates this file every time the user reports back. It is the one place that says **who does what next**.
Writer and reviewer: read it, never edit it. Last update: **17 Dec 2026, 23:50 PKT**.

## How tracking works
- The **writer** pushes commits prefixed with the card ID → the planner sees them in `git log`.
- The **reviewer** never pushes → the user pastes the reviewer's **VERDICT line** (and BLOCKING items, if any) into the planner chat.
- The **user** pastes Colab outputs the cards ask for into the planner chat.

## Track A — `main` (the app people use)
| Item | Writer | Reviewer | User (Colab) | Next action |
|---|---|---|---|---|
| T18 own videos, answer key, auto-jump, messages | ✅ pushed `ba60856`; planner check 17 Dec: all 185 tests pass | pre-check done (5 points, all accepted); **full review pending** | after approval: 4 checks in notebook 05 | Reviewer: `Review T18.` |
| T19 timeline under the video | not started | — | after approval: screenshot of both doc clips | Writer: `Do T19.` (can start now) |
| DATA FIX door annotation f123 → **f152** | — (planner did it; 17 Dec: checked that all 29 clips keep the right answer type, val 30 / test 56 queries) | — | **re-run notebooks 01 → 03 → 04** in a fresh runtime — not done yet | User: notebook 01 now |
| New calibration (`configs/calibration.json`) | — | — | notebook 03 → send JSON | Planner commits |
| New results + FINDINGS + viva guide | — | — | notebook 04 → send screenshots / zip | Planner rewrites FINDINGS + PDF |

## Track B — `v2` (improvements, separate branch)
| Card | Status |
|---|---|
| T10 setup + split cache | pushed `9d60e26` (10 Dec) — **review verdict unknown** (paste it when you have it) |
| T11 data v2 | waiting (updated for the corrected door times) |
| T12 contrast prompts · T13 hysteresis · T14 AST · T20 door opening | waiting |
| T15 calibrate experiments · T16 evaluate experiments · T17 pilot (optional) | waiting |
Order: Track A first (app + corrected results); then Track B from T11.

## Fallback branches
`demo-v1` (2 Dec app) · `demo-t09` (app before T18).
