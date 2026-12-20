# X-CLIP on Charades: opening vs closing

Model `microsoft/xclip-base-patch32` on cuda. 12 classes: Opening a door, Closing a door, Opening a window, Closing a window, Opening a refrigerator, Closing a refrigerator, Opening a closet/cabinet, Closing a closet/cabinet, Opening a laptop, Closing a laptop, Opening a book, Closing a book. Clips: train 1375, validation 244 (15% of training videos), test 660 (Charades' official test videos, never used for any choice).

| Version | What is trained | Test accuracy (all classes) | Opening vs closing right |
|---|---|---|---|
| A. Zero-shot | nothing | 21.4% | 45.8% |
| B. Linear probe | linear classifier on frozen video embeddings (best epoch 16) | 27.3% | 53.2% |
| C. Fine-tuned | top of X-CLIP, 23.6 M of 196.6 M parameters (best epoch 6 of 6) | 32.0% | 55.5% |

## Our own subway-door video (2-s windows inside the true opening or closing)

| Version | Windows called the right direction |
|---|---|
| zero shot | 6 of 14 |
| linear probe | 7 of 14 |
| fine tuned | 12 of 14 |

## Per class (test)

| Class | Test clips | Zero-shot | Fine-tuned |
|---|---|---|---|
| Opening a door | 80 | 9% | 42% |
| Closing a door | 80 | 26% | 25% |
| Opening a window | 17 | 29% | 29% |
| Closing a window | 10 | 30% | 40% |
| Opening a refrigerator | 58 | 2% | 41% |
| Closing a refrigerator | 45 | 80% | 40% |
| Opening a closet/cabinet | 80 | 5% | 8% |
| Closing a closet/cabinet | 80 | 12% | 15% |
| Opening a laptop | 30 | 17% | 17% |
| Closing a laptop | 32 | 12% | 47% |
| Opening a book | 80 | 51% | 41% |
| Closing a book | 68 | 6% | 51% |

Run time: 36.6 minutes. Figures: curves.png, accuracy.png, confusion.png, door_test.png.
