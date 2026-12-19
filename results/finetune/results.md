# CLAP on ESC-50: zero-shot vs linear probe vs fine-tuning

Model `laion/larger_clap_general` on cuda. Train folds 1-3 (1200 clips), best epoch chosen on fold 4 (400), test = fold 5 (400 clips, 50 classes), never used for any choice.

| Version | What is trained | Test accuracy |
|---|---|---|
| A. Zero-shot | nothing | 87.0% |
| B. Linear probe | a linear classifier on frozen embeddings (best epoch 5) | 94.7% |
| C. Fine-tuned | last audio stage + projection + cosine classifier, 26.0 M of 193.9 M parameters (best epoch 8 of 12) | 95.2% |

## Most confused pairs after fine-tuning (test fold)

| True | Predicted as | Clips |
|---|---|---|
| laughing | coughing | 3 |
| laughing | crying_baby | 2 |
| helicopter | airplane | 2 |
| water_drops | drinking_sipping | 1 |
| snoring | breathing | 1 |
| sneezing | coughing | 1 |
| sea_waves | wind | 1 |
| pig | hen | 1 |

## Biggest gains from fine-tuning (test fold, per class)

| Class | Zero-shot | Fine-tuned |
|---|---|---|
| hen | 0% | 100% |
| chirping_birds | 25% | 88% |
| washing_machine | 50% | 100% |
| insects | 62% | 100% |
| snoring | 50% | 88% |

Run time: 6.1 minutes. Figures: curves.png, accuracy.png, confusion.png, tsne.png.
