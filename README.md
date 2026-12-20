# Video Moment Search

Type the sound you are looking for, and the video jumps to it.
Example: in a 1-minute documentary, type *jet engine* → the player jumps to the fighter-jet take-off.
It also answers the project's timing question: *"Find the gunshot sound while the door closes."* →
`gunshot 24.10–24.40 s, during the door closing` → click to jump there (and "No match found." if the shot comes after the door has closed).

Deep learning semester project — Farhan Mahmood (231673), Mustapha Hassan (231691), Qasim Tariq (231613).

## How it works
1. **Analyse once.** The video is cut into overlapping windows every 0.25 s.
   **CLAP** (`laion/larger_clap_general`) turns each 1-s piece of sound into an embedding;
   **X-CLIP** (`microsoft/xclip-base-patch32`) turns each 2-s piece of picture (8 frames) into an embedding. Both are cached.
2. **Search any words (free text).** Your words become a text embedding and are compared with every window.
   A moment is returned when it beats a set of "background" descriptions (silence, talking, music, …) **and**
   stands out from the rest of this video (robust z-score). Results are ranked; click one to jump there.
   Modes: *sound*, *picture*, or both joined by "while/when/during" (then the sound must overlap the picture).
3. **Calibrated questions** (gunshot, dog bark, door closing) use thresholds tuned on validation clips, and the
   **overlap rule**: a sound counts only if its interval overlaps the door-closing interval. A baseline that averages
   the two scores is the comparison.

## Results (test clips, settings frozen on validation)
| | Overlap rule | Baseline |
|---|---|---|
| Real matches found | 0.80 | 1.00 |
| False matches (all negatives) | **0.043** | 0.109 |
| False matches when the sound comes at the wrong time | **0.00** | 0.25 |

Sounds are found with exact times (dog bark F1 1.00, gunshot F1 0.83); the door closing itself is the weak part.
**Deep learning experiment (notebook 06):** on ESC-50 (50 sound classes, 400 test clips), training lifted CLAP from
87.0% zero-shot to 94.7% (linear probe) and 95.2% (fine-tuning its last audio stage).
**Notebook 07:** fine-tuning X-CLIP on Charades opening/closing clips raised 12-class accuracy from 21.4% to 32.0%,
and on our own door video the direction was right in 12 of 14 windows (zero-shot: 6 of 14); it overfits on 1,375 clips.

Details and limits: [results/FINDINGS.md](results/FINDINGS.md).

## Run it (Google Colab, T4 GPU)
| Step | Notebook |
|---|---|
| **Demo web app** (start here) | [05_demo](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/05_demo.ipynb) |
| 1. Download sources and build the test clips | [01_prepare_data](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/01_prepare_data.ipynb) |
| 2. Check the models | [02_model_check](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/02_model_check.ipynb) |
| 3. Calibrate on validation clips | [03_calibrate](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/03_calibrate.ipynb) |
| 4. Evaluate on test clips (+ free-text check) | [04_evaluate](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/04_evaluate.ipynb) |
| 6. Deep learning: fine-tune CLAP on ESC-50 (zero-shot vs linear probe vs fine-tuning) | [06_finetune_clap](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/06_finetune_clap.ipynb) |
| 7. Deep learning: fine-tune X-CLIP on Charades (opening vs closing) | [07_finetune_xclip](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/07_finetune_xclip.ipynb) |

The demo notebook builds everything it needs (clips and the demo documentary) on its own. Your own videos work too:
any format, up to 60 s (longer videos are trimmed), converted automatically.

Viva guide (simple explanations, numbers, Q&A): [docs/Video_Moment_Search_Viva_Guide.pdf](docs/Video_Moment_Search_Viva_Guide.pdf). Design and decisions: [PLAN.md](PLAN.md). Data sources and licenses: [ATTRIBUTION.md](ATTRIBUTION.md).
