# T03 — Media decoding + CLAP / X-CLIP scorers + indexer (notebook 02)

**Depends on:** T02 · **Commit prefix:** `T03:` · **Read first:** PLAN.md §3, §4, §11 (limits), §13

## Goal
Turn an MP4 into a `VideoIndex`: validate it, decode audio and frames on one clock, score every 0.25-s grid point with CLAP (sounds)
and X-CLIP (actions), store raw scores + audio envelope, and cache the result by video id.

## Files to create (only these)
`vms/media.py`, `vms/models.py`, `vms/indexer.py`, `notebooks/02_model_check.ipynb`,
`tests/test_media.py` (ffmpeg-based, skipped if ffmpeg/PyAV missing), `tests/test_indexer.py` (fake scorers, no models).

## vms/media.py
```python
class MediaError(Exception):  """Message is safe to show to the user."""

@dataclass
class ProbeInfo:
    path: str; size_bytes: int; duration: float; format_name: str
    video_codec: str | None; audio_codec: str | None
    width: int | None; height: int | None; fps: float | None
    format_start: float; video_start: float | None; audio_start: float | None

def probe(path: str) -> ProbeInfo                       # uses vms.ffmpeg_utils.ffprobe_json; first video + first audio stream
def validate(info: ProbeInfo, cfg: AppConfig) -> None   # raises MediaError (user-facing messages below)
def decode_audio(path: str, sr: int = 48000, duration: float | None = None) -> np.ndarray
    # vms.ffmpeg_utils.decode_audio_mono (its aresample async/first_pts=0 keeps a delayed audio start on the playback clock),
    # then pad with zeros / trim to round(duration * sr) when duration is given.
def decode_video_frames(path: str, short_side: int = 224) -> tuple[list[np.ndarray], np.ndarray]
    # PyAV. Returns (frames RGB uint8 with shorter side = short_side, aspect kept, even dims; pts seconds float64).
    # pts = frame.time (or frame.pts * stream.time_base) MINUS container.start_time/1e6 (0 if None). Keep decode order sorted by pts.
def frame_indices_for_window(pts: np.ndarray, center: float, window: float = 2.0, n: int = 8) -> list[int]   # PLAN §3 rule
def audio_window(audio: np.ndarray, sr: int, center: float, length: float = 1.0) -> np.ndarray               # zero-padded
```
Validation messages (exact):
- not `.mp4` extension or `"mp4" not in format_name` → `"Please upload an MP4 file."`
- no H.264 video or no AAC audio → `"Only MP4 files with H.264 video and AAC audio are supported."`
- duration > `cfg.max_duration_s` + 1e-3 → `"Video is longer than 60 seconds."`
- size > `cfg.max_bytes` → `"File is larger than 100 MiB."`

## vms/models.py
```python
def pick_device() -> str                                  # "cuda" if torch.cuda.is_available() else "cpu"

class ClapScorer:
    def __init__(self, model_name: str, device: str, padding: str = "repeatpad", batch_size: int = 32): ...
    def embed_texts(self, texts: list[str]) -> torch.Tensor          # (T, D), L2-normalized, cached per tuple(texts)
    def score_windows(self, windows: list[np.ndarray], texts: list[str], progress=None) -> np.ndarray   # (N, T) cosine, float32
```
- `ClapModel.from_pretrained`, `ClapProcessor.from_pretrained`; `model.eval()`, `torch.no_grad()`, fp32.
- Audio features: call the **feature extractor directly** (version-safe):
  `processor.feature_extractor(list_of_1d_float32_arrays, sampling_rate=48000, padding=self.padding, return_tensors="pt")`
  → `model.get_audio_features(**features_on_device)`. Text: `processor.tokenizer(texts, padding=True, return_tensors="pt")` → `model.get_text_features(...)`.
- L2-normalize both again before the dot product. `progress(done, total)` called after each batch if given.

```python
class XClipScorer:
    def __init__(self, model_name: str, device: str, batch_size: int = 16): ...
    def score_windows(self, clips: list[list[np.ndarray]], texts: list[str], progress=None) -> tuple[np.ndarray, np.ndarray]
        # returns (cosine (N, T), logits (N, T)), float32
```
- `XCLIPModel`, `XCLIPProcessor`. Each clip = list of 8 RGB frames in time order.
  `pixel_values = processor(videos=clips_batch, return_tensors="pt")["pixel_values"]` (shape B×8×3×224×224);
  text via `processor.tokenizer(texts, padding=True, return_tensors="pt")`.
- **Full forward pass** `model(input_ids=…, attention_mask=…, pixel_values=…)`; `logits = out.logits_per_video`;
  `cosine = logits / model.logit_scale.exp()` (PLAN §4.1 — the text side is video-conditioned, so do not use get_text_features).

```python
def class_scores(matrix: np.ndarray, texts: list[str], prompts_by_class: dict[str, list[str]]) -> dict[str, np.ndarray]
    # mean over each class's prompt columns
def softmax_class_scores(logits: np.ndarray, texts: list[str], prompts_by_class: dict[str, list[str]]) -> dict[str, np.ndarray]
    # softmax over ALL columns per row, then sum each class's columns
```

## vms/indexer.py
```python
def video_id_for(path: str) -> str          # first 16 hex of sha256(file bytes), read in 1 MiB chunks

class Indexer:
    def __init__(self, cfg: AppConfig, cache_dir: str = "/content/vms_cache", device: str | None = None,
                 clap: ClapScorer | None = None, xclip: XClipScorer | None = None): ...
        # models are created lazily on first use (or injected — tests inject fakes)
    def load_models(self) -> None                # create both scorers now (used for warm-up)
    @property
    def models_loaded(self) -> bool
    def config_hash(self) -> str
        # sha256 (first 12 hex) of json.dumps(sorted) of: model names, step, windows, frames, sample_rate, clap_padding,
        # action_score_mode, every class's prompts. NOT thresholds/norms (those are applied at search time).
    def cache_path(self, video_id: str) -> str   # f"{cache_dir}/{video_id}_{config_hash}.json"
    def load_cached(self, video_id: str) -> VideoIndex | None
    def index_video(self, path: str, video_id: str | None = None, progress=None, use_cache: bool = True) -> VideoIndex
```
`index_video` steps (record wall-clock seconds for each in `timings`: `decode_s`, `clap_s`, `xclip_s`, `total_s`):
1. `probe` + `validate`; duration = probe duration.
2. `decode_audio(path, sr, duration)`; `env_db = rms_envelope_db(audio, sr, cfg.envelope_frame)` (from `vms.refine`).
3. `decode_video_frames(path)`; `grid = grid_times(duration, step)`.
4. CLAP: audio windows for every grid point; texts = all prompts of all **sound** classes (config order, de-duplicated); `class_scores`.
5. X-CLIP: for every grid point build the 8-frame clip with `frame_indices_for_window`; texts = all prompts of all **action** classes;
   `class_scores` on cosine, or `softmax_class_scores` on logits if `action_score_mode == "softmax"`.
6. Build `VideoIndex` (raw_scores for **all** 7 classes, env_db, device, config_hash, timings), write JSON cache atomically (tmp file + rename), return it.
`progress(fraction: float, stage: str)`: decode 0→0.1, clap 0.1→0.4, xclip 0.4→1.0 (per batch), then `(1.0, "done")`.
`use_cache=True` returns a cached index if one exists for this video id + config hash.

## notebooks/02_model_check.ipynb (thin)
1. Markdown: purpose. 2. Setup (PLAN §13); build data if missing. 3. `cfg = load_config()`; `Indexer(cfg)`; `load_models()`; print device.
4. Index `val_gun_A_pos_24.6` and `val_bark_A_pos_08.0` → print timings.
5. Plot for each: raw scores over time for its sound class and `door_closing` with GT sound / door intervals shaded (from `data/manifest/events.csv`).
6. Print min / median / max raw score per class (helps the planner sanity-check the default priors).
7. Markdown: "Send the printed timings and the min/median/max table to the planner chat."

## Tests
`tests/test_media.py` (skip if ffmpeg or PyAV missing): make a 3-s MP4 in a tmp dir with ffmpeg lavfi
(`testsrc=size=128x128:rate=30` + a `sine` tone, audio input with `-itsoffset 0.5`, `-c:v libx264 -c:a aac`):
`probe` finds h264/aac, duration ≈ 3; `validate` passes; a `.mkv` copy / a 61-s file / an mp3-audio file each raise the right message
(build only what is quick); `decode_audio` → the tone's first loud sample is at 0.5 s ± 0.03 (delayed start preserved);
`decode_video_frames` → ~90 frames, pts increasing, first pts ≈ 0; `frame_indices_for_window` hand-checked on a synthetic pts array
(including clamping at both ends); `audio_window` zero-padding at both ends.
`tests/test_indexer.py`: fake ClapScorer/XClipScorer objects (return deterministic arrays shaped (N, T)) + monkeypatched media functions
(or the tiny lavfi clip if ffmpeg exists): index has len(grid) scores for all 7 classes; cache file written and reused (second call does not call scorers);
config_hash changes when a prompt changes but not when a threshold changes; progress ends at (1.0, "done").

## Acceptance
- `pytest -q` passes on CPU (no model downloads in tests).
- In Colab (user): notebook 02 runs; indexing a 30-s clip on a T4 takes well under a minute; plots show the sound score peaking near the GT sound.

## Reviewer focus
Clock alignment (container start subtraction, delayed audio start), frame selection rule, X-CLIP full forward + logit_scale division,
CLAP feature-extractor call with `sampling_rate=48000` and the configured padding, `torch.no_grad()`/`eval()`, batching, cache key excludes thresholds.

## Hand-back
Summary + test result + "Run notebook 02 in Colab and send the timings and score table to the planner."
