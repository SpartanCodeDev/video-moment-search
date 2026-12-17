# Project tracker (planner-owned)

Last update: **18 Dec 2026, 01:25 PKT**. Since 18 Dec the planner chat does all roles itself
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
| Free-text rule (vocabulary + top-1, `a6587a2`); check: test 18/18 found, 18/20 clean; demo 9/9, 3/3 | `results/FINDINGS.md` |

## Checked end to end in Colab (18 Dec, 01:05–01:25, notebook 05 on a T4)
| Check | Result |
|---|---|
| Notebook 05 "Run all" from a fresh runtime (clips + demo documentary + server + pre-analysis) | all ready; Option A link works (the trycloudflare link failed to open — use Option A or B) |
| Demo documentary: *jet engine* | jumps to 38.1 s; one moment 38.1–51.9 s |
| *a dog barking* (absent) | "No match found." |
| Picture mode: *an airplane* | 48.4–53.4 s (strong), 34.1–46.4 s (likely) |
| *Find the gunshot sound while the door closes* on doc_overlap / doc_wrongtime | 24.10–24.40 s returned / "No match found." |
| Upload a non-MP4 (.ogv, longer than 60 s) through the API | converted + trimmed, analysed, *jet engine* found |
| Free-text check re-run with the final rule | test 18/18 found, 18/20 clean; demo 9/9, 3/3 |
| All unit tests | pass |

## Track B — `v2` branch (improvement plan, not for this delivery)
T10–T17, T20 stay as planned work ("future work" in the viva).

## Fallback branches
`demo-v1` (2 Dec app) · `demo-t09` (app before T18).
