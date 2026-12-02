# T01 — Repo skeleton + data preparation (notebook 01)

**Depends on:** nothing · **Commit prefix:** `T01:` · **Read first:** PLAN.md §1, §2, §3, §9, §13

## Goal
One Colab notebook that downloads the sources, helps a human confirm the door-closing frames, and builds every clip,
ground-truth file and query used later. All logic lives in `vms/data_prep.py`; the notebook only calls it.

## Files to create (only these)
- `requirements.txt`, `.gitignore`, `pytest.ini`, `vms/__init__.py` (empty)
- `vms/ffmpeg_utils.py`
- `vms/data_prep.py`
- `scripts/prepare_data.py`
- `notebooks/01_prepare_data.ipynb`
- `tests/test_data_prep.py`

Do **not** create other `vms/` modules (later cards own them). Do not edit planner-owned files.

## requirements.txt (exactly)
```
transformers==4.46.3
av>=12.0
fastapi>=0.110
uvicorn>=0.29
python-multipart>=0.0.9
httpx>=0.27
numpy>=1.24
pandas>=2.0
pyyaml>=6.0
soundfile>=0.12
matplotlib>=3.7
pillow>=10.0
requests>=2.31
pytest>=8.0
# torch is preinstalled on Colab: do not add it here.
```
`.gitignore`: `data/raw/ data/work/ data/assets/ data/clips/ data/manifest/ cache/ uploads/ __pycache__/ .ipynb_checkpoints/ *.pyc results/*.zip`
`pytest.ini`: `testpaths = tests`, `addopts = -q`.

## vms/ffmpeg_utils.py
```python
def require_tools() -> None
    """Raise RuntimeError('ffmpeg/ffprobe not found ...') if either is missing (shutil.which)."""
def run(cmd: list[str], input_bytes: bytes | None = None) -> bytes
    """subprocess.run(check=False, capture_output=True); on non-zero exit raise RuntimeError with the command and the last 2000 chars of stderr."""
def ffprobe_json(path: str) -> dict
    """ffprobe -v error -print_format json -show_format -show_streams <path> → parsed dict."""
def decode_audio_mono(path: str, sr: int = 48000) -> np.ndarray
    """float32 mono. ffmpeg -v error -i path -map 0:a:0 -af aresample={sr}:async=1:first_pts=0 -ac 1 -f f32le -"""
def decode_video_rgb(path: str, fps: int = 30, size: int = 480) -> np.ndarray
    """(N, size, size, 3) uint8. -vf fps={fps},scale={size}:{size}:force_original_aspect_ratio=decrease,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2  -pix_fmt rgb24 -f rawvideo -"""
def encode_video_with_audio(frames: np.ndarray, fps: int, audio: np.ndarray, sr: int, out_path: str) -> None
    """Raw rgb24 frames via stdin + audio from a temporary 16-bit WAV (soundfile).
    -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p -r {fps} -c:a aac -b:a 128k -ar {sr} -ac 1
    -t {len(frames)/fps} -movflags +faststart. Do not use -shortest."""
def mux_audio(video_path: str, audio: np.ndarray, sr: int, out_path: str) -> None
    """Keep the video stream (-c:v copy), replace audio with `audio` (AAC 128k, 48 kHz mono), -map 0:v:0 -map 1:a:0, +faststart."""
```

## vms/data_prep.py — functions (keep these names and signatures)

**Download & provenance**
```python
SOURCES: dict  # key -> {"title": <Commons title>, "file": <local name>}  exactly as PLAN §9.1
USER_AGENT = "VideoMomentSearch/0.1 (university deep learning project; Google Colab)"
def download_sources(raw_dir: str) -> list[str]
    # URL https://commons.wikimedia.org/wiki/Special:FilePath/<title>, requests with the User-Agent, follow redirects, timeout 60.
    # Skip files that exist with size > 0. On failure print: "Could not download <title>. Upload it manually as data/raw/<file>
    # (page: https://commons.wikimedia.org/wiki/File:<title>)" and continue. Return the list of missing files.
def fetch_license_info(out_path: str) -> dict
    # One GET to https://commons.wikimedia.org/w/api.php?action=query&prop=imageinfo&iiprop=url|extmetadata&format=json&titles=File:A|File:B|...
    # Save {key: {"title", "page_url", "file_url", "license", "artist", "description"}} (HTML tags stripped) to out_path (sources.json).
    # Never crash: on any error write "unknown" values and print a warning.
```
**Door**
```python
def motion_energy(frames: np.ndarray) -> np.ndarray          # e[0] = 0; e[i] = mean |gray_i - gray_{i-1}| (gray = mean of RGB, float32)
def suggest_door_segments(energy: np.ndarray, rel_thresh: float = 0.25, merge_gap: int = 5, min_len: int = 5) -> list[tuple[int, int]]
    # 3-frame moving average; frames > rel_thresh * max are "moving"; runs merged if gap <= merge_gap; drop runs shorter than min_len.
    # Returns half-open [start, end) frame runs in time order.
def suggest_door_annotation(segments: list[tuple[int, int]]) -> dict
    # closing = LAST segment: closing_start_frame = start, closing_end_frame = end (first frame after the motion = first fully closed frame).
    # opening = the segment before it, if any (else None). Same JSON keys as PLAN §9.2, fps = 30, note = "auto-suggested".
def save_motion_plot(energy, segments, path: str) -> None     # x axis = frame index, shaded segments
def save_contact_sheet(frames, first: int, last: int, path: str, cols: int = 8, tile: int = 160) -> None
    # every frame in [first, last] as a tile labelled "f{idx}  {idx/30:.3f}s"
def door_frame_map(n_src: int, closing_start_frame: int, out_frames: int = 900, fps: int = 30, targets=(7.8, 23.8)) -> np.ndarray
    # rules in PLAN §9.2. offset_j = round(target_j * fps) - closing_start_frame; ValueError if any offset < 0 or copies overlap.
def door_ground_truth(ann: dict, fps: int = 30, targets=(7.8, 23.8)) -> list[dict]
    # events.csv rows for one clip (clip_id filled by caller): gt-door-0/1 (kind "action", label "door_closing"),
    # gt-open-0/1 (kind "aux", label "door_opening") only if opening frames are given. method = "frame_annotation".
    # closing: start = target, end = target + (closing_end_frame - closing_start_frame) / fps
    # opening: start = target + (opening_start_frame - closing_start_frame) / fps, end likewise with opening_end_frame
def build_door_frames(raw_dir: str, ann: dict) -> np.ndarray   # (900, 480, 480, 3) via decode_video_rgb + door_frame_map
```
**Sound assets**
```python
def rms_db(x: np.ndarray, sr: int, frame: float = 0.01) -> np.ndarray   # non-overlapping frames, 20*log10(rms + 1e-10)
def find_segments(x, sr, db_below_peak: float = 30.0, min_gap: float = 0.15, min_len: float = 0.03, frame: float = 0.01) -> list[tuple[float, float]]
def cut_asset(x, sr, seg, pre: float = 0.02, post: float = 0.05, max_len: float = 1.0, fade: float = 0.01) -> np.ndarray   # peak → 0.708 (−3 dBFS)
def build_assets(raw_dir: str, assets_dir: str, manifest_dir: str, work_dir: str) -> dict
    # bark_A = segment 0 of barking_of_a_dog.ogg; bark_B = segment 0 of barking_of_a_dog_2.ogg;
    # gun_A = segment 0 of gunshots_8.ogg; gun_B = segment 1 of gunshots_8.ogg (fewer than 2 segments → RuntimeError with a clear message).
    # Save <asset_id>.wav (48 kHz mono float32). assets.json: {asset_id: {label, source_key, segment_index, duration, onset_offset, offset_offset}}
    # where onset/offset_offset = the largest find_segments() segment of the CUT asset. Save work_dir/assets.png (4 waveforms with cut points).
```
**Clips, ground truth, queries**
```python
def clip_specs() -> list[dict]
    # Exactly the 29 clips of PLAN §9.4: {"clip_id", "split", "asset_id" (None for door_silent), "onsets": list[float]}
def place_sounds(n_samples: int, sr: int, asset: np.ndarray, onsets: list[float], onset_offset: float) -> np.ndarray
    # placement = onset - onset_offset; start index = round(placement * sr); add asset; clip to [-1, 1]
def measure_sound_intervals(audio: np.ndarray, sr: int, planned_onsets: list[float], asset_duration: float, db_below_peak: float = 30.0) -> list[tuple[float, float]]
    # for each onset: window [onset - 0.5, onset + asset_duration + 0.5]; frames >= (window peak - 30 dB); first frame start → last frame end
def build_clips(root: str) -> None
    # Builds data/clips/test_door_silent.mp4 if missing (build_door_frames + encode_video_with_audio with silent audio),
    # then every other clip via mux_audio on top of it (assets from data/assets + assets.json).
    # Measures sound GT on the decoded FINAL mp4; RuntimeError if |measured onset - planned| > 0.03.
    # Writes data/manifest/clips.csv and events.csv (columns exactly as PLAN §9.6). GT sound ids gt-snd-0, gt-snd-1 in time order.
def generate_queries(clips: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame
    # Rules PLAN §9.5. query_id = f"{clip_id}__{n}". Deterministic phrasing rotation. Returns queries.csv rows.
def verify_clips(root: str) -> pd.DataFrame
    # ffprobe every clip: h264 + aac present, duration 30.0 ± 0.05, avg fps 30, audio 48000 Hz. Returns a table with an "ok" column;
    # raises RuntimeError listing failures.
def save_waveform_overview(root: str, clip_ids: list[str], path: str) -> None
    # decoded audio of each clip with GT sound (one colour) and door_closing (another colour) shaded
```

## scripts/prepare_data.py
`argparse` subcommands, all with `--root` (default `.`):
`download` (download + sources.json) · `door-suggest` (decode source, motion plot, contact sheet of the suggested closing segment ±10 frames
**and** the opening segment ±10 frames, print + save `data/work/door_source.json`) · `door-build` · `assets` · `clips` · `queries` · `verify` ·
`all` (= **download** → door-build → assets → clips → queries → verify). `all` must work in a **fresh Colab runtime** where `data/raw/` is empty:
- It starts with the same step as `download` (sources + `sources.json`). Files already present are skipped, so re-running is cheap.
- If any source is still missing after downloading, it exits with a clear message listing the missing files and where to upload them. It must not continue into `door-build`.
- It reads the annotation from `data/annotations/door_source.json` if present, else `data/work/door_source.json`. If neither exists, it exits with a clear message saying "Run notebook 01 first".
- `door-build` writes only `data/clips/test_door_silent.mp4`, and `clips` reuses it.

## notebooks/01_prepare_data.ipynb (thin)
1. Markdown: what this notebook does (5 lines, plain English).
2. Setup cell (PLAN §13) + `!ffmpeg -version | head -1`.
3. `download` → show sources.json as a table.
4. `door-suggest` → display motion plot + contact sheets; print suggested numbers.
5. Markdown for the human: "closing_start = first frame where the door starts to close; closing_end = first frame where it is fully closed.
   Edit the numbers in the next cell if needed, run it, then send the printed JSON to the planner chat."
6. Annotation cell: if `data/annotations/door_source.json` exists → load and print it; else a dict pre-filled from the suggestion → save to `data/work/door_source.json` and print.
7. `all` → show assets.png, the verify table, waveforms.png.
8. Summary: clip counts per split, query counts per split × qtype (must match PLAN: val 30, test 56), head of each CSV.

## Tests — tests/test_data_prep.py (CPU, offline; ffmpeg tests use `pytest.mark.skipif(shutil.which("ffmpeg") is None, ...)`)
1. `door_frame_map(273, 200)`: length 900; `m[234] == 200`; `m[714] == 200`; `m[0] == 0`; frames between the copies == 272.
2. `door_frame_map(273, 240)` raises `ValueError` (offset < 0).
3. `door_ground_truth({"fps":30,"closing_start_frame":200,"closing_end_frame":247,"opening_start_frame":None,"opening_end_frame":None})` → two closings `[7.8, 7.8+47/30]`, `[23.8, 23.8+47/30]`, no aux rows.
4. `find_segments` on synthetic audio (silence + three 0.2-s noise bursts at 0.5, 1.0, 2.0 s) → 3 segments, boundaries within ±0.011 s.
5. `place_sounds`: onset 24.1, onset_offset 0.02 → first non-zero sample index == `round(24.08 * 48000)`.
6. `measure_sound_intervals` on synthetic → within ±0.011 s.
7. `generate_queries` on a hand-made mini manifest (one positive clip, one wrong-time clip, one two-sound clip, the door_silent clip) → correct qtypes,
   expected ids, 3 queries per sound clip, 2 for door_silent.
8. `clip_specs()` → 29 clips, 10 val, 19 test, unique ids, ids follow `{split}_{asset}_{suffix}`.
9. `all` in an empty temp root, with the download function monkeypatched to return missing files → exits with the "missing files" message and never calls the door-build step. Use a monkeypatch or a spy; no network.
10. (ffmpeg) `encode_video_with_audio` 30 frames 64×64 + 1 s of audio → ffprobe shows h264 + aac, duration ≈ 1.0 (±0.05); `decode_audio_mono` length within 48000 ± 1100.

## Acceptance
- `pytest -q` passes (ffmpeg tests may skip if ffmpeg is missing).
- In Colab (run by the user): notebook 01 runs top to bottom; verify table all `ok`; 29 clips; every clip has 2 `door_closing` rows in events.csv;
  queries: val 30, test 56.

## Reviewer focus
Frame map + GT arithmetic (off-by-one between "first fully closed frame" and interval end), onset placement using `onset_offset`,
measurement on the **final** mp4, ffmpeg argument lists (no shell strings), query rules vs PLAN §9.5, notebook stays thin.

## Hand-back to the user
What was built, test result, and: "Run notebook 01 in Colab; send the printed door JSON to the planner."
