# What the evaluation shows

*Written by the planner from the notebook 04 run of **18 Dec 2026** (Tesla T4, corrected door annotation, settings frozen on
the validation clips on 17 Dec). Validation numbers come from `configs/calibration.json` → `val_summary`.
Nothing was re-tuned after seeing the test results. Counts: test = 10 positive, 8 wrong-time, 20 absent-sound,
18 absent-action queries on 19 clips; val = 6 / 4 / 10 / 10 on 10 clips.*

## Short answer
1. **The scope document's paired test passes for both methods.** Gunshot (and dog bark) at 24.1 s, during the second
   closing → returned with the exact time; at 27.1 s, after the closing → "No match found."
2. **The overlap rule makes fewer false matches; the baseline finds more real ones.**
   False-match rate 4.3% vs 10.9%; on "wrong time" questions 0 of 8 wrong vs 2 of 8 wrong.
   Real matches found: 8 of 10 vs 10 of 10.
3. **The sounds are recognised very well, the door closing is not.** Dog bark F1 = 1.00, gunshot F1 = 0.83 (exact
   times, tIoU ≥ 0.5). X-CLIP's door-closing events never line up with the true closing at tIoU ≥ 0.5 (0 of 38):
   it sees "something moving at the door" but cannot tell opening from closing (mean scores 0.141 / 0.142 / 0.138 for
   closing / opening / still). The overlap rule still works because it only needs the sound to fall **inside** a
   detected door event; its misses include the dog bark at 8.9 s, at the very end of the first closing.
4. **The type-anything search (the app's main use) runs on CLAP alone** and does not depend on the weak door detector —
   see "Free-text search" below.

## Test results (19 clips, sound-boundary refinement on)

| | Overlap rule | Baseline (average) |
|---|---|---|
| Positive retrieval (real matches found) | **0.80** (8/10) | **1.00** (10/10) |
| False-match rate (all negative questions) | **0.043** (2/46) | 0.109 (5/46) |
| … wrong time (sound after the closing) | **0.00** (0/8) | 0.25 (2/8) |
| … absent sound | 0.10 | 0.15 |
| … absent action (door never closes) | 0.00 | 0.00 |
| Instance precision / recall / F1 | 0.80 / 0.67 / 0.73 | 0.67 / 1.00 / 0.80 |

With refinement **off** (same thresholds) both methods collapse (positive retrieval 0.0 and 0.1): cutting the sound
interval at 30 dB below its peak, the same rule as the ground truth, is what makes the times exact.

**Recognition accuracy** (events vs ground truth, tIoU ≥ 0.5):

| class | precision | recall | F1 | predicted / true |
|---|---|---|---|---|
| dog bark | 1.00 | 1.00 | 1.00 | 10 / 10 |
| gunshot | 0.71 | 1.00 | 0.83 | 14 / 10 |
| door closing | 0.00 | 0.00 | 0.00 | 95 / 38 |

**Speed:** 14.7 s ± 0.7 s to analyse a 30-s clip on a T4 (decode 1.5 s, CLAP 7.0 s, X-CLIP 6.2 s). After that, new searches on the
same video reuse the cached scores and embeddings, so only the typed words are encoded.

## Validation (10 clips, the clips the settings were chosen on)

| | Overlap rule | Baseline |
|---|---|---|
| Positive retrieval | 1.00 | 1.00 |
| False-match rate | 0.042 | 0.042 |
| Instance precision / recall / F1 | 0.89 / 1.00 / 0.94 | 0.80 / 1.00 / 0.89 |

Choices made on validation: CLAP input padded with silence (AUC 0.996 for gunshot vs 0.977 with repeat-padding);
X-CLIP scored by cosine (AUC 0.885 vs 0.846 softmax); motion gate 4.0 (door AUC 0.614 → 0.885, keeps 90% of
opening windows, so it is "motion", not "closing"); thresholds dog 0.85, gunshot 0.70, door 0.85, baseline 0.75.

## Free-text search
Typing any words (no fixed list): the words go through CLAP's (sound) or X-CLIP's (picture) text encoder and are
compared with every stored window. A window matches when the words describe it **better than every one of 47
everyday sound descriptions** (23 for pictures) and its probability against them is at least 0.3. Results are ranked.

**How the rule was chosen (be open about this):** the validation clips could not tell the candidate rules apart
(every rule: 10/10 found, 0/10 false alarms), so the rule was chosen on the demo documentary — a development video.
A first rule that also required the moment to "stand out" from the rest of the video (z-score ≥ 2) failed there:
it rejected long scenes (the 20-s jet take-off is a third of the video) and let "a baby crying" fire on the rooster.
**The test clips were not used for the choice.** Run 18 Dec, `scripts/free_text_check.py` (notebook 04; re-run in
notebook 05 after adding "join moments less than 1 s apart" — same numbers):

| Check | Found at rank 1 | No confident result when absent |
|---|---|---|
| **Test clips** (held out) — "a gunshot", "a dog barking" on 19 clips | **18 / 18** | **18 / 20** |
| Demo documentary (development video) — 5 sound + 4 picture searches, 3 absent sounds | 9 / 9 | 3 / 3 |

The 2 test false alarms are "a gunshot" marked *likely* (not *strong*) for 0.25 s right after a real dog bark
(9.38–9.62 s and 25.38–25.62 s). Demo answers: *church bells* → 0.0 s, *a rooster crowing* → 31.6 s,
*jet engine* → one moment 38.1–51.9 s, picture *an airplane* → 48.4 s, *a subway train* → 14.9 s; *a dog barking*, *a baby crying*,
*a gunshot* → nothing.

## Deep learning experiment: fine-tuning CLAP on ESC-50 (19 Dec)
*Notebook 06, `scripts/finetune_clap_esc50.py`, Colab T4, 6.1 minutes. Files: `results/finetune/`.*

ESC-50 = 2,000 five-second clips, 50 everyday sound classes. Train on folds 1–3 (1,200 clips), choose the best epoch
on fold 4 (400), test on fold 5 (400 clips), which was never used for any choice.

| Version | What is trained | Test accuracy |
|---|---|---|
| A. Zero-shot (what the app used) | nothing | 87.0% |
| B. Linear probe | a linear classifier on frozen CLAP embeddings (best epoch 5) | 94.7% |
| C. Fine-tuned | CLAP's last audio stage + projection + a cosine classifier started from the zero-shot text vectors: 26.0 M of 193.9 M parameters, 12 epochs, SpecAugment (best epoch 8) | **95.2%** |

- Training on 1,200 labelled clips lifts accuracy by about 8 points over zero-shot (87.0% → 95.2%).
- Fine-tuning beats the linear probe by only 0.5 points (2 of 400 clips): most of the gain comes from training a
  classifier on CLAP's features; one run on one split cannot separate B and C.
- Largest per-class gains: hen 0% → 100%, chirping birds 25% → 88%, washing machine 50% → 100%, insects 62% → 100%.
- Remaining confusions are sounds that are similar: laughing → coughing (3 clips), helicopter → airplane (2).
- The t-SNE plot of the 10 ESC-10 classes shows clear clusters both before and after: for those easy classes the
  embeddings were already well separated; the gains are in the harder classes above.
- Caveat: CLAP's pre-training data and ESC-50 both draw on Freesound recordings, so zero-shot may be optimistic.

## Deep learning experiment 2: fine-tuning X-CLIP on Charades (opening vs closing, 20 Dec)
*Notebook 07, `scripts/finetune_xclip_charades.py`, Colab T4, 36.6 minutes. Files: `results/xclip_finetune/`.*

Charades (AllenAI) = 9,848 everyday indoor videos with timed action labels. We kept 12 classes, opening vs closing
for door, window, refrigerator, closet/cabinet, laptop and book, and cut one 2-s clip (8 frames) from the middle of
each action. Train 1,375 clips, validation 244 (15% of the training videos), test 660 from Charades' official test
videos (never used for any choice). Chance = 8.3% for the 12 classes, 50% for opening-vs-closing.

| Version | What is trained | Test accuracy (12 classes) | Opening vs closing right | Our door video: windows right |
|---|---|---|---|---|
| A. Zero-shot (what the app uses) | nothing | 21.4% | 45.8% | 6 of 14 |
| B. Linear probe | linear classifier on frozen video embeddings | 27.3% | 53.2% | 7 of 14 |
| C. Fine-tuned | top 2 vision layers + frame-integration transformer + projection (23.6 M of 196.6 M), 6 epochs | **32.0%** | **55.5%** | **12 of 14** |

- Training helps: +10.6 points on the 12 classes, and on our own subway-door video the fine-tuned model calls the
  direction right in 12 of 14 windows (zero-shot: 6 of 14, worse than a coin).
- But the task stays hard: opening-vs-closing on Charades is only 55.5%, a little above chance.
- Clear overfitting: training accuracy reached 89% while validation stayed near 38% and validation loss rose after
  epoch 2. 1,375 clips are too few for 23.6 M trainable parameters.
- On our door video the fine-tuned model is confident during the opening (P(closing) about 0.3) but only just above
  0.5 during the closing (about 0.55–0.6): the 12 of 14 rests on a thin margin and 14 overlapping windows.
- Next steps: use all Charades training clips (not 160 per class), stronger regularisation (fewer unfrozen layers,
  dropout, early stopping), and a temporal model that compares the first and last frames.

## Limits (say these in the viva)
- **Door closing vs opening:** X-CLIP (trained on Kinetics actions) has no "door closing" concept at this scale.
  A fine-tuned action model or a dedicated door-state classifier would be the fix.
- **Small test set:** 19 short clips built from 4 Commons recordings; numbers are evidence, not a benchmark.
- **One door video:** every door event comes from the same 9.1-s subway clip.
- **Training:** the app itself still uses CLAP and X-CLIP zero-shot; the fine-tuned models were evaluated on ESC-50, Charades and our door video only.
- **Free text depends on the vocabulary:** a sound that is not in the 47-word list competes only with its nearest
  neighbours (CLAP heard the rooster as "a siren" in 23 of 40 windows, yet *a rooster crowing* still ranks first
  where the rooster crows). The vocabulary lives in `configs/config.yaml` and can be extended.
