# How the three chats work together

| Chat | Effort | Job | Writes to the repo? |
|---|---|---|---|
| **Planner** (this plan's author) | max | Owns PLAN.md, task cards, config, the door annotation and `calibration.json`. Fixes the plan when something breaks. | Yes — planner-owned files only |
| **Writer** | medium | Implements one task card at a time, exactly as written. | Yes — code, tests, notebooks |
| **Reviewer** | extra high | Checks the writer's work against the card, PLAN.md and REVIEW.md. Runs the tests. | No |

The repo is the single source of truth. Nobody pastes code between chats — only short messages.

## The loop for each card (T01 → T06)

```
Writer: "Do T0X."  ──►  pushes commits "T0X: ..."  ──►  hand-back summary
                                    │
Reviewer: "Review T0X."  ◄──────────┘   (meanwhile the writer already starts T0X+1)
        │
        ├─ APPROVE ─────────────► tell the planner "T0X approved" (+ paste any Colab output if the card asked you to run a notebook)
        └─ CHANGES NEEDED ──────► paste only the BLOCKING list to the writer: "Fix T0X review: …"
                                   writer pushes "T0X-fix: …" → reviewer re-checks only those items
```

Time-saving rules (24-hour deadline):
- The writer moves on to the next card while the reviewer reviews the previous one.
- Only **BLOCKING** findings go back to the writer. SHOULD-FIX items wait for the buffer time at the end, NITs are ignored.
- At most one fix round per card. If it is still blocked, bring it to the planner.
- If the writer or reviewer thinks the plan is wrong, they stop and say so — the user brings that to the planner. Nobody redesigns on their own.

## Starter prompt — paste once into the WRITER chat

```
You are the WRITER for "Video Moment Search", a university deep learning project with a ~24-hour deadline.
Repo: SpartanCodeDev/video-moment-search — attach it with push access and clone it.

Rules:
1. Before every task, pull the repo and read PLAN.md, WORKFLOW.md and the task card in tasks/ (e.g. tasks/T01_data.md).
2. Implement exactly what the card says: same file names, function names, signatures and behaviour. Do not change PLAN.md,
   configs/config.yaml, tasks/ or other planner-owned files. If something in the card is impossible or contradicts PLAN.md,
   stop and explain instead of redesigning.
3. Keep the code simple and readable for a beginner: small functions, docstrings, comments on the "why".
4. Tests must run on CPU with no internet and no model downloads. Run `pytest -q` before every push.
5. Commit straight to main. Every commit message starts with the card ID ("T01: ...", fixes "T01-fix: ...").
   Run `git pull --rebase` before `git push`.
6. You cannot run Colab. Make notebooks thin (logic in vms/), valid JSON (.ipynb, nbformat 4), with no saved outputs.
7. Finish every task with a short hand-back: what you built, the pytest result, anything you could not do,
   and exactly what the user should run in Colab.
Reply "Ready" and wait for my first task.
```
Then for each card: **`Do T01.`** · after a review: **`Fix T01 review: <paste BLOCKING list>`**

## Starter prompt — paste once into the REVIEWER chat

```
You are the REVIEWER for "Video Moment Search", a university deep learning project with a ~24-hour deadline.
Repo: SpartanCodeDev/video-moment-search — attach it (read access is enough) and clone it. Never push.

For each review request "Review T0X":
1. git pull. Read PLAN.md, REVIEW.md and tasks/T0X_*.md.
2. See the work with: git log --oneline --grep "^T0X" and git show <each commit>.
3. Run pytest -q (CPU). Also run any quick check the card's "Reviewer focus" suggests.
4. Report findings in three groups — BLOCKING, SHOULD-FIX, NIT — using the format in REVIEW.md
   (file:line, what is wrong, why it matters, the concrete fix). Do not rewrite the code yourself.
5. End with exactly one verdict line: "VERDICT: APPROVE" or "VERDICT: CHANGES NEEDED" (only when there is at least one BLOCKING item).
Be strict about correctness (timing math, interval rules, metric definitions, data leakage, crashes) and relaxed about style.
Reply "Ready" and wait for my first request.
```
Then for each card: **`Review T01.`** · after fixes: **`Re-check T01 fixes.`**

## What to tell the PLANNER (this chat)
- `T0X approved` — the planner updates the status table.
- Colab outputs the cards ask for: door frame JSON (after notebook 01), timings + score table (after 02), `calibration.json` (after 03), metrics table (after 04).
- Anything confusing, failing, or a disagreement between writer and reviewer.

## Order of work and your manual steps
1. **T01** → you run notebook 01 → send the door JSON to the planner (the planner commits `data/annotations/door_source.json`).
2. **T02** (no Colab step).
3. **T03** → you run notebook 02 → send timings + score table to the planner.
4. **T04** → you can try notebook 05 (the demo) any time after this.
5. **T05** → you run notebook 03 → send `calibration.json` to the planner (the planner commits it).
6. **T06** → you run notebook 04 → download `results.zip` → send the metrics table to the planner.
7. Final: run notebook 05 and rehearse the demo with `test_gun_B_doc_overlap` and `test_gun_B_doc_wrongtime`.

## Opening the notebooks in Colab
`https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/01_prepare_data.ipynb` (same pattern for 02–05).
Runtime → Change runtime type → T4 GPU. Run cells top to bottom.
To save a notebook *with outputs* for submission: File → Download → .ipynb after running it.
