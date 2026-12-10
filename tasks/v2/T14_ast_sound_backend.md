# T14 — AST sound backend (AudioSet-trained) as an alternative to CLAP

**Branch:** `v2` · **Commit prefix:** `T14:` · **Depends on:** T10 · **Read first:** PLAN.md §3, §4.1, §4.5, `vms/models.py`, `vms/indexer.py`

## Why
CLAP is a general audio–text model. AST (`MIT/ast-finetuned-audioset-10-10-0.4593`, in `transformers`) is trained to recognise exactly the
AudioSet classes we need ("Gunshot, gunfire", "Bark", …). With shorter windows it may also time sounds better without refinement.

## Config (planner adds on v2)
```yaml
models:
  sound_backend: clap              # switch: clap | ast ; clap = v1 behaviour
  ast: MIT/ast-finetuned-audioset-10-10-0.4593
  ast_batch_size: 32
audio:
  ast_window: 1.0                  # 1.0 or 0.5 s (chosen in calibration when backend = ast)
ast_labels:                        # AudioSet display names; class score = max sigmoid over these labels
  dog_bark: ["Bark", "Dog", "Yip", "Bow-wow"]
  gunshot: ["Gunshot, gunfire", "Machine gun", "Cap gun", "Fusillade", "Artillery fire"]
  handclap: ["Clapping", "Applause"]
  bell: ["Bell", "Church bell", "Jingle bell", "Bicycle bell", "Tubular bells", "Chime"]
```

## Changes
- `vms/models.py`:
```python
class AstScorer:
    def __init__(self, model_name: str, device: str, labels_by_class: dict[str, list[str]], batch_size: int = 32): ...
        # ASTForAudioClassification + ASTFeatureExtractor; eval(), no_grad(), fp32.
        # Map every label name to its index via model.config.label2id; a missing name → ValueError listing it (fail early, never silently).
    def score_windows(self, windows: list[np.ndarray], progress=None) -> dict[str, np.ndarray]
        # windows are 16 kHz mono float32; feature_extractor(windows, sampling_rate=16000, return_tensors="pt");
        # probs = sigmoid(logits); class score = max over its label columns. Returns {class: (N,)}.
```
- `vms/indexer.py`: when `sound_backend == "ast"`: decode the audio a second time at **16 kHz** (`media.decode_audio(path, sr=16000, duration)`),
  build windows of `ast_window` seconds centred on the grid (same `audio_window()` helper with length = ast_window, sr = 16000),
  apply `trim_to_audible` with the same floor, score with `AstScorer`. `audio_db` and `env_db` stay computed from the 48 kHz audio as today.
  Add backend, AST model, `ast_window`, `ast_labels` to **`audio_hash`** (T10).
- `vms/calibrate.py`: new diagnostic `diag_sound_backend(...)` (val clips): per sound class AUC for clap / ast@1.0 / ast@0.5, plus mean tIoU of
  **unrefined** sound events vs GT at the class's best-F1 threshold. When the experiment uses `ast`, choose `ast_window` by mean AUC (ties → 1.0).
- Notebook 02: if `sound_backend == "ast"` (set via a variable at the top, default "clap"), the plots work unchanged.

## Tests (CPU, offline)
- AstScorer with a fake model/extractor and a fake `label2id`: max-over-labels mapping; missing label → ValueError.
- Indexer with backend ast + fakes: 16-kHz windows of the right length; `audio_hash` changes with backend/window, `video_hash` does not.
- Backend clap → identical v1 numbers.

## Acceptance
`pytest -q` passes. (User, Colab) notebook 02 with `SOUND_BACKEND = "ast"` runs and the gunshot score peaks at the gunshot.

## Reviewer focus
Correct sample rate (16 kHz for AST, 48 kHz everywhere else), sigmoid not softmax, label names validated, hash placement.

## Hand-back
Summary + pytest result + "Run notebook 02 with SOUND_BACKEND = 'ast' and send the planner the score table and plots."
