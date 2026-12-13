# T19 — Timeline under the video (see *why* each answer came out)

**Branch:** `main` (app only) · **Commit prefix:** `T19:` · **Depends on:** T18 · Replaces the timeline part of the shelved T08.
**Read first:** `tasks/T08_demo_interface.md` §1a and the "Timeline" bullet of §2 — implement exactly that part, adapted as below.

## Goal
Under the video, a canvas that shows, for the last search: the sound score and its events, the action score and its events,
the thresholds, the returned overlap, the **answer key** for sample clips (T18 B), and a playhead that follows the video.
This is what lets anyone check by eye that the gunshot really sits inside the door closing.

## API (`vms/search.py`)
Add `timeline` to supported search responses exactly as T08 §1a (helper `timeline_for(index, sound_label, action_label, cfg, method)`;
`scores` = `gated_norm_scores`, `events` = `class_events`; `joint` only for the baseline). No other key changes.

## Page (`app/static/timeline.js` + small hooks in `app.js`)
- Two lanes: **Sound: <name>** and **Action: <name>**. Each lane: score line (0–1), dashed threshold line, filled bars for detected events.
- Answer key (sample clips only): thin grey bars under each lane (sound GT; door closing GT; door opening GT in a lighter grey, labelled "opening").
- The returned result(s): the overlap shaded across both lanes.
- x-axis in seconds with ticks every 5 s; vertical **playhead** at `video.currentTime` (update on `timeupdate`, and with `requestAnimationFrame` while playing).
- Click on the canvas → seek. Redraw on resize. Legend under it: "line = model score · dashed = threshold · coloured bar = detected · grey bar = answer key".
- Plain JS + canvas, no libraries, comments. Readable on a projector.

## Tests (CPU, offline)
`timeline` present with correct lengths for both methods; supplied-events index → `scores == []`; existing response keys unchanged; all earlier tests pass.

## Acceptance (user, Colab)
On `test_gun_B_doc_overlap` with the gunshot query: the gunshot bar sits at ≈ 24.1 s, the grey door-closing key spans 23.80–26.37 s, the overlap is
shaded, and the playhead moves while playing. On `test_gun_B_doc_wrongtime`: the gunshot bar at ≈ 27.1 s is outside every door bar → "No match found."

## Hand-back
Summary + pytest result + "Run notebook 05 and send the planner a screenshot of the timeline for both doc clips."
