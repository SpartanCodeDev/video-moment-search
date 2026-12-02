"""Calibration on the validation split (task T05, PLAN §4, §7, §9.7, §10).

In plain words: we try settings on practice clips (val), keep the ones that work
best, and freeze them in configs/calibration.json before anything is tested.
Nothing in this module ever looks at test clips or test queries.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import os
from typing import Callable

import numpy as np
import pandas as pd

from vms import media
from vms.config import AppConfig, load_config, with_class_overrides, with_overrides
from vms.events import grid_times
from vms.matcher import overlap
from vms.metrics import QueryOutcome, compute_query_metrics, tiou
from vms.models import class_scores, softmax_class_scores
from vms.refine import rms_envelope_db
from vms.search import class_events, search
from vms.types import VideoIndex

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)     # 19 values
CALIBRATED = ["dog_bark", "gunshot", "door_closing"]
PADDINGS = ["repeatpad", "pad"]
MODES = ["cosine", "softmax"]
MOTION_CANDIDATES = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def load_manifest(root: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """clips.csv, events.csv, queries.csv (empty cells stay empty strings)."""
    folder = os.path.join(root, "data", "manifest")
    read = lambda name: pd.read_csv(os.path.join(folder, name), keep_default_na=False)
    return read("clips.csv"), read("events.csv"), read("queries.csv")


def index_split(indexer, clips: pd.DataFrame, split: str, root: str) -> dict[str, VideoIndex]:
    """Index every clip of one split (the indexer's cache makes re-runs fast)."""
    out = {}
    for _, clip in clips[clips["split"] == split].iterrows():
        out[clip["clip_id"]] = indexer.index_video(os.path.join(root, clip["path"]))
        print(f"indexed {clip['clip_id']}")
    return out


def bin_mask(grid, intervals: list[tuple[float, float]], step: float) -> np.ndarray:
    """True for every grid bin [t - step/2, t + step/2] that overlaps any interval by > 0 s."""
    grid = np.asarray(grid, dtype=np.float64)
    mask = np.zeros(len(grid), dtype=bool)
    for start, end in intervals:
        mask |= np.array([overlap(t - step / 2, t + step / 2, start, end) > 0 for t in grid])
    return mask


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Chance that a random positive scores higher than a random negative (ties count 0.5).

    This is the Mann-Whitney U statistic divided by n_pos * n_neg; nan if a side is empty.
    """
    pos, neg = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _intervals(events: pd.DataFrame, clip_id: str, label: str) -> list[tuple[float, float]]:
    rows = events[(events["clip_id"] == clip_id) & (events["label"] == label)]
    return [(float(r.start), float(r.end)) for r in rows.itertuples()]


def _video_clips(path: str, cfg: AppConfig) -> tuple[np.ndarray, list[list[np.ndarray]], np.ndarray]:
    """Grid, the 8-frame X-CLIP clip for every grid point, and each window's motion.

    The motion values are computed exactly as the indexer does (same frames, same
    rule), so they equal the `motion` stored in the val indexes of this video.
    """
    duration = media.probe(path).duration
    frames, pts = media.decode_video_frames(path)
    grid = grid_times(duration, cfg.step)
    clips = [[frames[i] for i in media.frame_indices_for_window(pts, t, cfg.video_window, cfg.video_frames)]
             for t in grid]
    return grid, clips, np.array([media.window_motion(c) for c in clips])


def _audio_windows(path: str, cfg: AppConfig) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Grid, the CLAP input for every grid point (trimmed if trim_silence), and which windows are audible."""
    duration = media.probe(path).duration
    audio = media.decode_audio(path, cfg.sample_rate, duration)
    grid = grid_times(duration, cfg.step)
    windows = [media.audio_window(audio, cfg.sample_rate, t, cfg.audio_window) for t in grid]
    audible = np.array([np.max(rms_envelope_db(w, cfg.sample_rate, cfg.envelope_frame)) >= cfg.silence_floor_db
                        for w in windows])
    if cfg.trim_silence:  # same CLAP input as the indexer
        windows = [media.trim_to_audible(w, cfg.sample_rate, cfg.silence_floor_db) for w in windows]
    return grid, windows, audible


def _gated(scores: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Gated-out windows get the lowest possible score (-inf) for AUC computations."""
    return np.where(keep, scores, -np.inf)


def _keep_mask(index: VideoIndex, label: str, cfg: AppConfig) -> np.ndarray:
    """Windows that pass this class's gate (all True for an index without gate data)."""
    n = len(index.grid)
    if cfg.classes[label].kind == "sound" and len(index.audio_db) == n:
        return np.asarray(index.audio_db) >= cfg.silence_floor_db
    if cfg.classes[label].kind == "action" and len(index.motion) == n:
        return np.asarray(index.motion) >= cfg.motion_gate
    return np.ones(n, dtype=bool)


def _nan_to_none(value):
    """Make values JSON-safe: nan -> None, numpy numbers -> Python numbers (recursively)."""
    if isinstance(value, dict):
        return {str(k): _nan_to_none(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_nan_to_none(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _rank(value: float) -> float:
    """nan counts as the worst possible value when comparing."""
    return -math.inf if value is None or (isinstance(value, float) and math.isnan(value)) else value


# ---------------------------------------------------------------------------
# Diagnostics (val only)
# ---------------------------------------------------------------------------

def diag_door_prompts(xclip, clip_path: str, prompt_sets: dict[str, list[str]], contrast: list[str],
                      closing: list[tuple], opening: list[tuple], cfg) -> pd.DataFrame:
    """How well each door prompt set separates closing from everything else.

    One X-CLIP pass with all prompts together. Rows: one per prompt set, plus one
    "contrast" row (an 'opening' prompt) to see whether X-CLIP confuses opening
    with closing. The score curves are kept in df.attrs for the notebook plot.
    """
    grid, clips, motion = _video_clips(clip_path, cfg)
    keep = motion >= cfg.motion_gate
    texts = _unique([p for ps in prompt_sets.values() for p in ps] + list(contrast))
    cosine, _ = xclip.score_windows(clips, texts)
    sets = dict(prompt_sets)
    if contrast:
        sets["contrast"] = list(contrast)
    scores = class_scores(cosine, texts, sets)

    closing_m = bin_mask(grid, closing, cfg.step)
    opening_m = bin_mask(grid, opening, cfg.step)
    still_m = ~closing_m & ~opening_m
    mean = lambda s, m: float(s[m].mean()) if m.any() else float("nan")
    rows = []
    for name, prompts in sets.items():
        s = scores[name]
        rows.append({"prompt_set": name, "prompts": prompts,
                     "mean_closing": mean(s, closing_m),
                     "mean_opening": mean(s, opening_m) if opening else float("nan"),
                     "mean_stationary": mean(s, still_m),
                     "auc_closing_vs_rest": auc(_gated(s, keep)[closing_m], _gated(s, keep)[~closing_m])})
    df = pd.DataFrame(rows)
    df.attrs = {"grid": grid.tolist(), "series": {k: v.tolist() for k, v in scores.items()},
                "closing": list(closing), "opening": list(opening)}
    return df


def diag_clap_padding(make_clap: Callable, clip_paths: dict[str, str], events: pd.DataFrame,
                      cfg) -> pd.DataFrame:
    """Sound-class AUC for each CLAP padding mode, pooled over the clips of each class."""
    sound_prompts = {l: cfg.classes[l].prompts for l in cfg.sound_labels()}
    texts = _unique([p for ps in sound_prompts.values() for p in ps])
    audio = {cid: _audio_windows(path, cfg) for cid, path in clip_paths.items()}  # decode once
    rows = []
    for padding in PADDINGS:
        clap = make_clap(padding)
        pooled: dict[str, tuple[list, list]] = {}
        for cid, (grid, windows, audible) in audio.items():
            scores = class_scores(clap.score_windows(windows, texts), texts, sound_prompts)
            for label in sound_prompts:
                gt = _intervals(events, cid, label)
                if not gt:
                    continue  # this clip has no sound of this class
                m = bin_mask(grid, gt, cfg.step)
                pos, neg = pooled.setdefault(label, ([], []))
                gated = _gated(scores[label], audible)
                pos.append(gated[m])
                neg.append(gated[~m])
        for label, (pos, neg) in pooled.items():
            rows.append({"padding": padding, "class": label, "n_clips": len(pos),
                         "auc": auc(np.concatenate(pos), np.concatenate(neg))})
    return pd.DataFrame(rows, columns=["padding", "class", "n_clips", "auc"])


def diag_action_mode(xclip, clip_path: str, closing: list[tuple], cfg) -> pd.DataFrame:
    """door_closing AUC with plain cosine scores vs softmax over all action prompts."""
    grid, clips, motion = _video_clips(clip_path, cfg)
    keep = motion >= cfg.motion_gate
    action_prompts = {l: cfg.classes[l].prompts for l in cfg.action_labels()}
    texts = _unique([p for ps in action_prompts.values() for p in ps])
    cosine, logits = xclip.score_windows(clips, texts)
    m = bin_mask(grid, closing, cfg.step)
    rows = []
    for mode in MODES:
        if mode == "cosine":
            s = class_scores(cosine, texts, action_prompts)["door_closing"]
        else:
            s = softmax_class_scores(logits, texts, action_prompts)["door_closing"]
        g = _gated(s, keep)
        rows.append({"mode": mode, "auc": auc(g[m], g[~m])})
    return pd.DataFrame(rows)


def diag_motion_gate(indexes: dict[str, VideoIndex], events: pd.DataFrame, cfg,
                     candidates=MOTION_CANDIDATES) -> pd.DataFrame:
    """door_closing AUC for each motion-gate candidate (one val clip: all share the video).

    Also shows which share of closing / other / opening bins each gate keeps, so
    we can see whether the frozen frames are removed and how much opening survives.
    """
    clip_id = next(cid for cid in indexes if not events[(events["clip_id"] == cid)
                                                       & (events["label"] == "door_closing")].empty)
    index = indexes[clip_id]
    grid, motion = np.asarray(index.grid), np.asarray(index.motion)
    raw = np.asarray(index.raw_scores["door_closing"], dtype=np.float64)
    closing = bin_mask(grid, _intervals(events, clip_id, "door_closing"), index.step)
    opening = bin_mask(grid, _intervals(events, clip_id, "door_opening"), index.step)
    share = lambda keep, m: float(keep[m].mean()) if m.any() else float("nan")
    rows = []
    for gate in candidates:
        keep = motion >= gate if len(motion) == len(grid) else np.ones(len(grid), dtype=bool)
        g = _gated(raw, keep)
        rows.append({"motion_gate": float(gate), "auc": auc(g[closing], g[~closing]),
                     "closing_kept": share(keep, closing), "other_kept": share(keep, ~closing),
                     "opening_kept": share(keep, opening)})
    return pd.DataFrame(rows)


def choose_motion_gate(gate_df: pd.DataFrame) -> float:
    """Highest AUC; ties -> the smaller gate."""
    best = max(_rank(a) for a in gate_df["auc"])
    tied = gate_df[[_rank(a) == best for a in gate_df["auc"]]]
    return float(tied["motion_gate"].min())


def gate_stats(indexes: dict[str, VideoIndex], cfg) -> pd.DataFrame:
    """min / median / max raw score inside gated-in windows, per calibrated class and clip group."""
    rows = []
    for label in CALIBRATED:
        for group in ("gun", "bark"):
            values = [np.asarray(ix.raw_scores[label])[_keep_mask(ix, label, cfg)]
                      for cid, ix in indexes.items() if f"_{group}_" in cid]
            values = np.concatenate(values) if values else np.array([])
            rows.append({"class": label, "clips": group, "n_windows": len(values),
                         "min": float(values.min()) if len(values) else float("nan"),
                         "median": float(np.median(values)) if len(values) else float("nan"),
                         "max": float(values.max()) if len(values) else float("nan")})
    return pd.DataFrame(rows)


def choose_settings(door_df, clap_df, mode_df) -> dict:
    """Pick door prompts, CLAP padding and action score mode from the diagnostics."""
    sets = door_df[door_df["prompt_set"] != "contrast"]
    best_auc = max(_rank(a) for a in sets["auc_closing_vs_rest"])
    tied = sets[[_rank(a) == best_auc for a in sets["auc_closing_vs_rest"]]]
    door_row = tied[tied["prompt_set"] == "default"] if "default" in set(tied["prompt_set"]) else tied
    door_prompts = list(door_row.iloc[0]["prompts"])

    def mean_auc(padding):
        values = clap_df.loc[clap_df["padding"] == padding, "auc"].astype(float)
        return _rank(float(np.nanmean(values))) if values.notna().any() else -math.inf
    padding = "pad" if mean_auc("pad") > mean_auc("repeatpad") else "repeatpad"

    mode_auc = lambda m: _rank(float(mode_df.loc[mode_df["mode"] == m, "auc"].iloc[0]))
    mode = "softmax" if mode_auc("softmax") > mode_auc("cosine") else "cosine"
    return {"door_prompts": door_prompts, "clap_padding": padding, "action_score_mode": mode}


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

def norm_stats(indexes: dict[str, VideoIndex], label: str, cfg) -> tuple[float, float]:
    """(1st, 99th) percentile of one class's raw scores over the given (val) clips.

    Only windows that pass the class's gate count (PLAN §4.5); with fewer than
    10 such values we fall back to all values.
    """
    all_values = np.concatenate([np.asarray(ix.raw_scores[label], dtype=np.float64) for ix in indexes.values()])
    kept = np.concatenate([np.asarray(ix.raw_scores[label], dtype=np.float64)[_keep_mask(ix, label, cfg)]
                           for ix in indexes.values()])
    values = kept if len(kept) >= 10 else all_values
    lo, hi = float(np.percentile(values, 1)), float(np.percentile(values, 99))
    if hi <= lo:  # flat scores: widen a little so normalize() stays valid
        lo, hi = lo - 1e-3, hi + 1e-3
    return lo, hi


def _detected(events_found, gt_intervals) -> bool:
    """Every GT interval has some detected event with tIoU >= 0.5 (False if there is no GT)."""
    if not gt_intervals:
        return False
    return all(any(tiou((e.start, e.end), g) >= 0.5 for e in events_found) for g in gt_intervals)


def run_queries(indexes, queries: pd.DataFrame, events: pd.DataFrame, cfg,
                method: str) -> list[QueryOutcome]:
    """Run every non-test query whose clip is indexed and compare with the ground truth."""
    outcomes = []
    for q in queries.itertuples():
        if q.split == "test":
            continue  # calibration must never see test queries
        index = indexes[q.clip_id]
        response = search(index, q.text, cfg, method)
        predicted = [(r["sound"]["start"], r["sound"]["end"]) for r in response.get("results", [])]
        ids = [i for i in q.expected_event_ids.split(";") if i]
        clip_events = events[events["clip_id"] == q.clip_id]
        expected = [(float(r.start), float(r.end)) for r in clip_events.itertuples() if r.event_id in ids]
        outcome = QueryOutcome(q.query_id, q.qtype, predicted, expected)
        if q.qtype == "wrong_time":
            outcome.sound_detected = _detected(class_events(index, q.sound_label, cfg),
                                               _intervals(events, q.clip_id, q.sound_label))
            outcome.action_detected = _detected(class_events(index, q.action_label, cfg),
                                                _intervals(events, q.clip_id, q.action_label))
        outcomes.append(outcome)
    return outcomes


def objective(m: dict) -> tuple:
    """(positive retrieval - false-match rate, instance F1); nan counts as -inf."""
    first = m["positive_retrieval"] - m["false_match_rate"]
    return (_rank(first), _rank(m["instance_f1"]))


def _best_sound_threshold(indexes, queries, events, cfg, label):
    """Best θ for one sound class using only queries about that class (ties -> higher θ)."""
    best = None
    for theta in THRESHOLD_GRID:
        trial = with_class_overrides(cfg, label, threshold=float(theta))
        obj = objective(compute_query_metrics(run_queries(indexes, queries, events, trial, "overlap")))
        if best is None or obj >= best[1]:  # >= so a later (higher) θ wins ties
            best = (float(theta), obj)
    return best


def search_thresholds(indexes, queries, events, cfg) -> tuple[AppConfig, pd.DataFrame]:
    """Grid-search θ_door and, for each θ_door, the best θ per calibrated sound class.

    Sound classes without any val query keep their threshold and add nothing to the total.
    """
    sound_classes = [l for l in CALIBRATED if cfg.classes[l].kind == "sound"]
    rows = []
    for refine in (True, False):
        for theta_door in THRESHOLD_GRID:
            trial = with_overrides(cfg, refine_sound_boundaries=refine)
            trial = with_class_overrides(trial, "door_closing", threshold=float(theta_door))
            row = {"refine": refine, "theta_door_closing": float(theta_door), "total": 0.0}
            for label in sound_classes:
                class_queries = queries[queries["sound_label"] == label]
                if class_queries.empty:
                    continue
                theta, obj = _best_sound_threshold(indexes, class_queries, events, trial, label)
                row[f"theta_{label}"] = theta
                row[f"objective_{label}"] = obj[0]
                row["total"] += obj[0]
            rows.append(row)
    table = pd.DataFrame(rows)
    # Best total; ties -> refine on, then higher θ_door.
    table = table.sort_values(["total", "refine", "theta_door_closing"], ascending=False,
                              kind="stable").reset_index(drop=True)
    best = table.iloc[0]
    tuned = with_overrides(cfg, refine_sound_boundaries=bool(best["refine"]))
    tuned = with_class_overrides(tuned, "door_closing", threshold=float(best["theta_door_closing"]))
    for label in sound_classes:
        if f"theta_{label}" in best and not pd.isna(best[f"theta_{label}"]):
            tuned = with_class_overrides(tuned, label, threshold=float(best[f"theta_{label}"]))
    return tuned, table.head(10)


def choose_baseline_threshold(indexes, queries, events, cfg, target_pr: float) -> tuple[float, pd.DataFrame]:
    """θ_base whose val positive retrieval is closest to the overlap method's.

    Ties -> lower false-match rate -> higher θ.
    """
    rows = []
    for theta in THRESHOLD_GRID:
        trial = with_overrides(cfg, baseline_threshold=float(theta))
        m = compute_query_metrics(run_queries(indexes, queries, events, trial, "baseline"))
        gap = abs(m["positive_retrieval"] - target_pr)
        rows.append({"theta_base": float(theta), "positive_retrieval": m["positive_retrieval"],
                     "false_match_rate": m["false_match_rate"], "instance_f1": m["instance_f1"],
                     "pr_gap": math.inf if math.isnan(gap) else gap})
    table = pd.DataFrame(rows)
    # A nan false-match rate counts as the worst (+inf) when ranking.
    ranked = table.assign(_fmr=[math.inf if math.isnan(f) else f for f in table["false_match_rate"]])
    ranked = ranked.sort_values(["pr_gap", "_fmr", "theta_base"], ascending=[True, True, False],
                                kind="stable")
    return float(ranked.iloc[0]["theta_base"]), table


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_calibration(path: str, cfg: AppConfig, settings: dict, val_summary: dict) -> dict:
    """Write configs/calibration.json in the schema read by vms.config.load_config."""
    classes = {}
    for label in CALIBRATED:
        c = cfg.classes[label]
        prompts = settings.get("door_prompts", c.prompts) if label == "door_closing" else c.prompts
        classes[label] = {"norm": {"lo": float(c.norm_lo), "hi": float(c.norm_hi)},
                          "threshold": float(c.threshold), "prompts": list(prompts)}
    data = {
        "frozen_at": dt.datetime.now().isoformat(timespec="seconds"),
        "split_used": "val",
        "clap_padding": settings.get("clap_padding", cfg.clap_padding),
        "action_score_mode": settings.get("action_score_mode", cfg.action_score_mode),
        "refine_sound_boundaries": bool(cfg.refine_sound_boundaries),
        "baseline_threshold": float(cfg.baseline_threshold),
        "motion_gate": float(settings.get("motion_gate", cfg.motion_gate)),
        "classes": classes,
        "val_summary": _nan_to_none(val_summary),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return data


def _with_padding(clap, padding: str):
    """Same loaded CLAP model, different padding mode (no second model download)."""
    other = copy.copy(clap)
    other.padding = padding
    return other


def calibrate(root: str, indexer_factory, out_path: str = "configs/calibration.json") -> dict:
    """Full calibration on val. indexer_factory(cfg) must return an Indexer for that config.

    Returns a dict of tables (DataFrames) and the written calibration for the notebook.
    """
    if not os.path.isabs(out_path):
        out_path = os.path.join(root, out_path)
    # Start from config.yaml only: an old calibration.json must not influence a new one.
    cfg0 = load_config(os.path.join(root, "configs", "config.yaml"), None)
    clips, events, queries = load_manifest(root)
    val_clips = clips[clips["split"] == "val"]
    val_queries = queries[queries["split"] == "val"]
    val_events = events[events["clip_id"].isin(val_clips["clip_id"])]
    paths = {c.clip_id: os.path.join(root, c.path) for c in val_clips.itertuples()}

    # 1. Diagnostics (all val clips share the same door video, so one clip is enough for X-CLIP).
    base = indexer_factory(cfg0)
    base.load_models()
    # 1a. Motion gate first, from val indexes made with the default settings.
    default_indexes = index_split(base, val_clips, "val", root)
    gate_df = diag_motion_gate(default_indexes, val_events, cfg0)
    print(gate_df.to_string(index=False))
    motion_gate = choose_motion_gate(gate_df)
    print("chosen motion gate:", motion_gate)
    cfg0 = with_overrides(cfg0, motion_gate=motion_gate)
    door_clip = val_clips.iloc[0]["clip_id"]
    closing = _intervals(val_events, door_clip, "door_closing")
    opening = _intervals(val_events, door_clip, "door_opening")
    door_df = diag_door_prompts(base.xclip, paths[door_clip], cfg0.diagnostics.get("door_prompt_sets", {}),
                                cfg0.diagnostics.get("door_contrast_prompts", []), closing, opening, cfg0)
    print(door_df.drop(columns="prompts").to_string(index=False))
    clap_df = diag_clap_padding(lambda p: _with_padding(base.clap, p), paths, val_events, cfg0)
    print(clap_df.to_string(index=False))
    mode_df = diag_action_mode(base.xclip, paths[door_clip], closing, cfg0)
    print(mode_df.to_string(index=False))
    settings = choose_settings(door_df, clap_df, mode_df)
    settings["motion_gate"] = motion_gate
    print("chosen settings:", settings)

    # 2. Re-index val with the chosen settings (new config hash -> new cache entries).
    cfg1 = with_overrides(cfg0, clap_padding=settings["clap_padding"],
                          action_score_mode=settings["action_score_mode"])
    cfg1 = with_class_overrides(cfg1, "door_closing", prompts=settings["door_prompts"])
    indexer = indexer_factory(cfg1)
    if not indexer.models_loaded:  # reuse the loaded models instead of loading them again
        indexer.device = base.device
        indexer.clap = _with_padding(base.clap, settings["clap_padding"])
        indexer.xclip = base.xclip
    indexes = index_split(indexer, val_clips, "val", root)

    # 3. Normalization from val raw scores, then thresholds.
    cfg2 = cfg1
    for label in CALIBRATED:
        lo, hi = norm_stats(indexes, label, cfg2)
        cfg2 = with_class_overrides(cfg2, label, norm_lo=lo, norm_hi=hi)
    stats = gate_stats(indexes, cfg2)
    print(stats.to_string(index=False))
    cfg3, top10 = search_thresholds(indexes, val_queries, val_events, cfg2)
    overlap_m = compute_query_metrics(run_queries(indexes, val_queries, val_events, cfg3, "overlap"))
    theta_base, base_table = choose_baseline_threshold(indexes, val_queries, val_events, cfg3,
                                                       overlap_m["positive_retrieval"])
    cfg4 = with_overrides(cfg3, baseline_threshold=theta_base)
    baseline_m = compute_query_metrics(run_queries(indexes, val_queries, val_events, cfg4, "baseline"))

    thresholds = {label: cfg4.classes[label].threshold for label in CALIBRATED}
    thresholds["baseline"] = theta_base
    val_metrics = pd.DataFrame([overlap_m, baseline_m], index=["overlap", "baseline"])
    val_summary = {"overlap": overlap_m, "baseline": baseline_m, "thresholds": thresholds,
                   "refine_sound_boundaries": cfg4.refine_sound_boundaries,
                   "diagnostics": {"motion_gate": gate_df.to_dict("records"),
                                   "gate_stats": stats.to_dict("records"),
                                   "door_prompts": door_df.to_dict("records"),
                                   "clap_padding": clap_df.to_dict("records"),
                                   "action_mode": mode_df.to_dict("records")}}
    calibration = write_calibration(out_path, cfg4, settings, val_summary)
    return {"motion_gate": gate_df, "gate_stats": stats, "door_prompts": door_df, "clap_padding": clap_df, "action_mode": mode_df,
            "settings": settings, "threshold_top10": top10, "baseline_table": base_table,
            "val_metrics": val_metrics, "calibration": calibration, "path": out_path}
