# Video Moment Search

Find the moment a **sound** happens **while** a visible **action** happens in a short video.
Example: *"Find the gunshot sound while the door closes."* → `gunshot 24.10–24.62 s · door closing 23.88–25.13 s` → click to jump there.

Deep learning semester project — Farhan Mahmood (231673), Mustapha Hassan (231691), Qasim Tariq (231613).

**How it works:** CLAP (`laion/larger_clap_general`) scores 1-s audio windows against sound descriptions; X-CLIP (`microsoft/xclip-base-patch32`)
scores 8-frame, 2-s video windows against action descriptions; both on a 0.25-s grid. Per-class thresholds turn scores into events, and a sound is
returned only if its interval **overlaps** the action's interval. A baseline that averages the two scores is used for comparison.

## Run it (Google Colab, T4 GPU)
| Step | Notebook |
|---|---|
| 1. Download sources and build the test clips | [01_prepare_data](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/01_prepare_data.ipynb) |
| 2. Check the models | [02_model_check](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/02_model_check.ipynb) |
| 3. Calibrate on validation clips | [03_calibrate](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/03_calibrate.ipynb) |
| 4. Evaluate on test clips | [04_evaluate](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/04_evaluate.ipynb) |
| 5. Demo web app | [05_demo](https://colab.research.google.com/github/SpartanCodeDev/video-moment-search/blob/main/notebooks/05_demo.ipynb) |

Design and decisions: [PLAN.md](PLAN.md). Data sources and licenses: [ATTRIBUTION.md](ATTRIBUTION.md).
