# What the evaluation shows

> **Superseded (13 Dec 2026).** These numbers were measured with a door annotation that started each closing about 1 s too early (at the red warning lights, frame 123, instead of the panel motion, frame 152). The clips are being rebuilt with the corrected annotation (closings 7.800–9.400 and 23.800–25.400 s) and calibration + evaluation re-run. This file will be rewritten from the new results.

*Written by the planner. Test numbers are transcribed from the notebook 04 run of 2 Dec 2026 (Tesla T4, frozen settings);
validation numbers come from `configs/calibration.json` → `val_summary`. Nothing here was re-tuned after seeing the test results.
Counts: test = 10 positive, 8 wrong-time, 20 absent-sound, 18 absent-action queries; val = 6 / 4 / 10 / 10.*

## Short answer
1. **The scope document's paired test passes for both methods.** Gunshot (and dog bark) at 24.1 s, during the closing → returned;
   at 27.1 s, after the closing → "No match found." So this test **does not separate** the two methods.
2. **On the test clips, the overlap rule makes fewer false matches but misses more real ones.**
   False matches on sounds that are not in the clip: 5% vs 20%. Real matches found: 60% vs 100%.
3. **On the validation clips the baseline was slightly ahead** (false-match rate 0.29 vs 0.25, F1 0.52 vs 0.67).
   The evidence for the overlap rule is therefore **mixed**, and the main limit is the door detector, not the overlap rule itself.

## Test results (sound-boundary refinement on)

| | Overlap rule | Baseline (average) |
|---|---|---|
| Positive retrieval (≥ 1 correct result, tIoU ≥ 0.5) | 0.600 | **1.000** |
| False-match rate, all negatives | **0.239** | 0.391 |
| — wrong time | 0.000 | 0.000 |
| — absent sound | **0.050** | 0.200 |
| — absent action (uses the uncalibrated "person waving" class) | 0.556 | 0.778 |
| False-match rate without the uncalibrated class (wrong time + absent sound) | **0.036** (1/28) | 0.143 (4/28) |
| Instance precision / recall / F1 | 0.316 / 0.500 / 0.387 | 0.353 / 1.000 / **0.522** |
| Credited empty wrong-time results | 0 | 0 |

Without refinement both methods score 0 on positive retrieval and F1: 1-second audio windows are too coarse for sounds of about 0.3 s.

Recognition (events vs ground truth, tIoU ≥ 0.5, test): dog bark P 1.00 / R 1.00 · gunshot P 0.71 / R 1.00 · **door closing 0 / 38 matched**.
Speed: 13.6 s (± 0.6) to analyse a 30-s clip on a T4 (decode 1.5 s, CLAP 6.3 s, X-CLIP 5.8 s).

## Why

- **The door detector only finds the start of each closing.** Detected ≈ 23.38–24.88 s vs the true closing 23.80–26.37 s (tIoU ≈ 0.36).
  Sounds late in the closing (8.9 s, 24.9 s) find no door event, so the overlap rule rejects them. The baseline averages a strong sound score with a
  moderate door score at the same moment and still passes its threshold, so it finds them — and, for the same reason, returns more false matches.
- **The paired test cannot separate the methods.** After the door has closed, the video is static, so the motion gate sets the door score to 0.
  The baseline's average then drops below its threshold too, without any overlap logic. Wrong-time false-match rate is 0 for both.
- **No empty wrong-time result can be credited to the timing rule.** The scope requires both events to be detected (tIoU ≥ 0.5) first; the door never is.
- **Absent-action false matches come from an uncalibrated class.** Action scores are a softmax over only three actions, so when nothing matches,
  "person waving" gets the probability. The demo page blocks uncalibrated classes (T09); the metrics above still include them.
- **Localization with refinement is optimistic.** Refinement uses the same −30 dB rule that measured the ground truth; the no-refinement rows
  are the models' own timing.

## Future work (in order of expected payoff)
1. **Clips where the methods should disagree:** sounds just after the true end of a closing (+0.25 / 0.5 / 1.0 s) and loud sounds during weak door motion.
2. **Better action scores:** add "a still scene, nothing happening" and "sliding train doors opening" to the softmax, so the probability has somewhere to go
   and the opening is not taken for a closing.
3. **Better event edges:** hysteresis (a start threshold and a lower keep-going threshold) with a minimum duration; also report tIoU ≥ 0.3.
4. **A sound-event detector** trained on AudioSet (e.g. PANNs or AST), which outputs frame-level timing for "gunshot" and "dog bark".
5. **The 14-clip pilot from the scope** with real background noise and other scenes, so generalization can be tested (today one door video is in both splits).
