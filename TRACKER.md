# Project tracker (planner-owned)

Last update: **18 Dec 2026, 01:00 PKT**. Since 18 Dec the planner chat does all roles itself
(plan, write, review, run the Colab notebooks, check the outputs). Delivery: 18 Dec, about 11:20 PKT.

## Done
| Item | Commit / evidence |
|---|---|
| T18 own videos (any format, converted), answer key, auto-jump, clear messages | `ba60856` + planner fix `1f84a4d` (no video cut by a short audio track) |
| T19 timeline under the video (score lanes, thresholds, events, answer key, playhead, click to seek) | `7b3ba33` |
| Door annotation fix f123 → f152, clips rebuilt, calibration re-frozen (notebook 03, 17 Dec) | `4ea2043`, `277ded9` |
| Test evaluation re-run (notebook 04, 18 Dec) → `results/FINDINGS.md` | this update |
| T21 free-text search (type any sound / picture; ranked moments; sound/picture/both) | `885fd6c` + planner fix `a3cc259` |
| Demo documentary (~54 s, real Commons scenes: bells, subway doors, rooster, F-16) | `scripts/make_demo_video.py` |

## In progress
| Item | Status |
|---|---|
| Free-text decision rule | val clips do not separate the rules (all 10/10, 0 false alarms); diagnosing on the demo video |
| Free-text check on test clips + demo → FINDINGS | after the rule is fixed |
| Viva guide PDF with corrected numbers and free-text search | after FINDINGS |
| Final demo run (notebook 05) in Colab | last step |

## Track B — `v2` branch (improvement plan, not for this delivery)
T10–T17, T20 stay as planned work ("future work" in the viva).

## Fallback branches
`demo-v1` (2 Dec app) · `demo-t09` (app before T18).
