# T02 — Core logic (no models): types, config, events, refinement, parser, matcher, baseline, metrics, search

**Depends on:** T01 (repo skeleton) · **Commit prefix:** `T02:` · **Read first:** PLAN.md §3–§8, §10, `configs/config.yaml`

## Goal
All the pure-Python logic of the system, fully unit-tested on CPU. No model, ffmpeg or network code here.
Later cards (indexer, API, calibration, evaluation) only call these functions.

## Files to create (only these)
`vms/types.py`, `vms/config.py`, `vms/events.py`, `vms/refine.py`, `vms/query.py`, `vms/matcher.py`, `vms/baseline.py`,
`vms/metrics.py`, `vms/search.py`, and tests `tests/test_events.py`, `test_refine.py`, `test_query.py`, `test_matcher.py`,
`test_baseline.py`, `test_metrics.py`, `test_search.py`, `test_config.py`.

## vms/types.py
```python
@dataclass(frozen=True)
class Event:
    event_id: str
    label: str
    start: float
    end: float
    score: float
    def to_dict(self) -> dict; @staticmethod def from_dict(d: dict) -> "Event"

@dataclass(frozen=True)
class ParsedQuery:
    supported: bool
    text: str
    sound_label: str | None = None
    action_label: str | None = None
    connector: str | None = None
    message: str | None = None
    example: str | None = None

@dataclass(frozen=True)
class MatchResult:
    sound: Event
    action: Event | None
    overlap: float
    def to_dict(self) -> dict      # {"sound": {...}, "action": {...} or None, "overlap": float}

@dataclass
class VideoIndex:
    video_id: str
    duration: float
    step: float
    grid: list[float]
    raw_scores: dict[str, list[float]]          # class label -> raw score per grid point (PLAN §4.1)
    env_frame: float = 0.01
    env_db: list[float] = field(default_factory=list)   # audio RMS envelope in dB (PLAN §4.4)
    config_hash: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    device: str = ""
    supplied_events: dict[str, list[Event]] | None = None   # if set, used instead of score-derived events for those labels
    def to_dict(self) -> dict; @staticmethod def from_dict(d: dict) -> "VideoIndex"   # JSON-safe round trip
```

## vms/config.py
```python
@dataclass
class ClassConfig:
    label: str; kind: str            # "sound" | "action"
    display: str; aliases: list[str]; prompts: list[str]
    norm_lo: float; norm_hi: float; threshold: float; calibrated: bool = False

@dataclass
class AppConfig:
    step: float; audio_window: float; video_window: float; video_frames: int
    sample_rate: int; clap_padding: str; clap_model: str; xclip_model: str
    clap_batch_size: int; xclip_batch_size: int; action_score_mode: str
    refine_sound_boundaries: bool; refine_db_below_peak: float; refine_search_pad: float; refine_floor_db: float
    envelope_frame: float; baseline_threshold: float
    max_duration_s: float; max_bytes: int; connectors: list[str]; example_query: str
    classes: dict[str, ClassConfig]
    diagnostics: dict
    def sound_labels(self) -> list[str]; def action_labels(self) -> list[str]   # config order

def load_config(config_path: str = "configs/config.yaml", calibration_path: str | None = "configs/calibration.json") -> AppConfig
    # Reads YAML. If calibration_path exists, apply overrides: top-level keys clap_padding, action_score_mode,
    # refine_sound_boundaries, baseline_threshold; and per class in "classes": norm {lo, hi}, threshold, prompts (optional) → calibrated=True.
    # Unknown class names in calibration → ValueError. Paths are relative to the current working directory unless absolute.
def with_overrides(cfg: AppConfig, **changes) -> AppConfig   # copy with top-level fields replaced (used by calibration)
def with_class_overrides(cfg: AppConfig, label: str, **changes) -> AppConfig   # copy with one class's fields replaced
```
`calibration.json` schema (written by T05):
```json
{"frozen_at": "ISO time", "split_used": "val", "clap_padding": "repeatpad", "action_score_mode": "cosine",
 "refine_sound_boundaries": true, "baseline_threshold": 0.45,
 "classes": {"gunshot": {"norm": {"lo": 0.02, "hi": 0.41}, "threshold": 0.6, "prompts": ["..."]}},
 "val_summary": {}}
```

## vms/events.py
```python
def grid_times(duration: float, step: float) -> np.ndarray          # PLAN §3 (K = floor(duration/step + 1e-9) + 1)
def normalize(scores, lo: float, hi: float) -> np.ndarray           # PLAN §4.2; ValueError if hi <= lo
def scores_to_events(norm_scores, grid, threshold: float, label: str, step: float, duration: float) -> list[Event]   # PLAN §4.3
```

## vms/refine.py
```python
def rms_envelope_db(audio: np.ndarray, sr: int, frame: float = 0.01) -> np.ndarray   # non-overlapping frames, 20*log10(rms + 1e-10)
def refine_interval(env_db, frame: float, start: float, end: float, db_below_peak: float = 20.0,
                    search_pad: float = 0.5, floor_db: float = -60.0) -> tuple[float, float]   # PLAN §4.4
def refine_event(event: Event, env_db, frame: float, cfg: AppConfig) -> Event   # same id/label/score, new start/end
```

## vms/query.py
```python
def parse_query(text: str, cfg: AppConfig) -> ParsedQuery   # rules PLAN §5, aliases from cfg.classes
```

## vms/matcher.py
```python
def overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float   # min(ends) - max(starts) (may be <= 0)
def match_events(sound_events: list[Event], action_events: list[Event]) -> list[MatchResult]   # PLAN §6 exactly
```

## vms/baseline.py
```python
def baseline_search(norm_sound, norm_action, grid, threshold: float, step: float, duration: float,
                    sound_label: str, action_label: str) -> list[MatchResult]     # PLAN §7 (no refinement here)
```

## vms/search.py
```python
def class_events(index: VideoIndex, label: str, cfg: AppConfig) -> list[Event]
    # supplied_events for that label if present (never refined);
    # else normalize raw_scores[label] with the class's norm → scores_to_events with the class threshold;
    # then, if the class is a sound and cfg.refine_sound_boundaries and index.env_db: refine each event.
def search(index: VideoIndex, text: str, cfg: AppConfig, method: str = "overlap") -> dict
    # PLAN §8 response. method "overlap" → match_events(class_events(S), class_events(A)).
    # method "baseline" → baseline_search on normalized scores of S and A; refine each result's sound interval if enabled.
    # Unknown method → ValueError. Results converted with to_dict(); message "No match found." when empty.
    # Unsupported query → {"supported": False, "message", "example", "vocabulary": {"sounds": [...display], "actions": [...display]}}
```

## vms/metrics.py
```python
@dataclass
class QueryOutcome:
    query_id: str
    qtype: str                                   # positive | wrong_time | absent_sound | absent_action
    predicted: list[tuple[float, float]]         # predicted sound intervals (in result order)
    expected: list[tuple[float, float]]          # GT sound intervals (empty for negatives)
    sound_detected: bool | None = None           # wrong_time only (PLAN §10)
    action_detected: bool | None = None          # wrong_time only

def tiou(a: tuple[float, float], b: tuple[float, float]) -> float
def pair_one_to_one(preds, gts, thr: float = 0.5) -> list[tuple[int, int, float]]      # PLAN §10 greedy rule
def compute_query_metrics(outcomes: list[QueryOutcome], thr: float = 0.5) -> dict
    # keys: positive_retrieval, false_match_rate, fmr_wrong_time, fmr_absent_sound, fmr_absent_action,
    # instance_precision, instance_recall, instance_f1, credited_empty_wrong_time (fraction), credited_empty_count,
    # n_positive, n_negative, n_wrong_time, n_absent_sound, n_absent_action, n_predictions, n_gt.
    # Any ratio with a zero denominator → float("nan").
def event_detection_metrics(pred: list[tuple[float, float]], gt: list[tuple[float, float]], thr: float = 0.5) -> dict
    # {"precision", "recall", "f1", "n_pred", "n_gt", "n_matched"} (nan for 0/0)
```

## Tests (all CPU, offline). Use a tiny test config built in a fixture from `configs/config.yaml`.
**events:** `grid_times(1.0, 0.25)` → [0, .25, .5, .75, 1.0]; a single active bin in the middle → one event `[t-0.125, t+0.125]`;
first bin active → start clipped to 0; last bin active → end clipped to duration; score exactly == threshold counts as active;
two separate runs → ids `x-000`, `x-001`; nothing active → `[]`; `normalize` clipping and `hi <= lo` error.
**refine:** synthetic envelope (−100 dB everywhere, a 0.3-s burst at 0 dB starting at 2.0 s) → refined `(2.0, 2.3)` (±0.011);
all-silent region → interval unchanged; search pad clipped at the clip start.
**query:** "Find the gunshot sound while the door closes." → gunshot/door_closing/while; "find the dog bark when the door is closing" → dog_bark/door_closing/when;
"Show me a dog barking while the doors close" → ok; "Where's the bell when someone waves" → bell/person_waving;
unsupported: "", "find the gunshot", "gunshot while door closes when bell", "find the door closes while the gunshot" (reversed),
"find the cat meow while the door closes", "find the gunshot while the window opens". Unsupported carries message + example.
**matcher:** overlap > 0 matches; touching (`s.end == v.start`) does **not**; sound fully inside action; two qualifying actions → bigger overlap wins;
equal overlap → earlier `v.start` wins; equal overlap and start → smaller event_id wins; output sorted by sound start even if input is not;
empty inputs → `[]`; a sound with no qualifying action produces no result.
**baseline:** hand-made normalized arrays → expected runs, ids `joint-000…`, start/end from bins, score = max average.
**metrics:** tIoU examples (identical = 1, disjoint = 0, touching = 0, half overlap); one-to-one: two predictions on one GT → 1 match;
`compute_query_metrics` on 6 hand-made outcomes (2 positive, 2 wrong_time, 1 absent_sound, 1 absent_action) with every key checked by hand;
credited empty requires empty prediction **and** both detection flags True.
**search (replicates the scope's evidence):** a `VideoIndex` with `supplied_events` — `dog_bark` `[24.1, 24.6]`, `door_closing` `[7.8, 9.367]` and `[23.8, 25.367]` —
query "Find the dog bark while the door closes" → exactly one result: sound 24.1–24.6, action 23.8–25.367, overlap 0.5.
Move the bark to `[27.1, 27.6]` → `results == []`, `message == "No match found."`. Also: score-derived path with small synthetic raw scores
and `refine_sound_boundaries=False`; `method="baseline"` runs; unsupported query shape; `to_dict`/`from_dict` round trip of `VideoIndex` through `json.dumps`.
**config:** loads `configs/config.yaml` (7 classes, 4 sounds, 3 actions); a temporary calibration.json overrides gunshot threshold/norm/prompts and sets calibrated=True;
unknown class in calibration → ValueError.

## Acceptance
`pytest -q` passes; no imports of torch/transformers/av/fastapi in these modules.

## Reviewer focus
Strict `>` overlap and tie-breaks (PLAN §6); bin/event edges (PLAN §3–§4.3); refinement only for score-derived **sound** events and done **before** matching;
metric denominators and nan handling; parser rules exactly as PLAN §5 (no fuzzy matching).

## Hand-back
Summary + test count. Nothing for the user to run in Colab for this card.
