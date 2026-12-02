"""Evaluation on the test split with the FROZEN settings (task T06, PLAN §10).

Nothing here tunes anything: the config (with configs/calibration.json applied)
is used exactly as given. Both methods are run with sound-boundary refinement
on and off, as promised in the deviations list (PLAN §1).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure  # object-oriented API: no GUI backend needed

from vms.calibrate import _detected, _intervals, index_split, load_manifest
from vms.config import AppConfig, with_overrides
from vms.metrics import (QueryOutcome, compute_query_metrics, event_detection_metrics,
                         pair_one_to_one)
from vms.search import class_events, gated_norm_scores, search

METHODS = ["overlap", "baseline"]
DETECTION_CLASSES = ["dog_bark", "gunshot", "door_closing"]
HEADLINE_SUFFIXES = ["doc_overlap", "doc_wrongtime"]
HEADLINE_ASSETS = ["gun_B", "bark_B"]
NO_MATCH = "No match found."
PLAN_PATH = Path(__file__).resolve().parents[1] / "PLAN.md"


# ---------------------------------------------------------------------------
# Running queries
# ---------------------------------------------------------------------------

def _fmt_intervals(intervals) -> str:
    """[(1.0, 2.5)] -> '1.000-2.500'; several joined with '; '; none -> ''."""
    return "; ".join(f"{s:.3f}-{e:.3f}" for s, e in intervals)


def run_split_queries(indexes, queries: pd.DataFrame, events: pd.DataFrame, cfg,
                      method: str) -> tuple[list[QueryOutcome], list[dict]]:
    """Run the given queries (already filtered to one split) and build per-query rows.

    Same steps as vms.calibrate.run_queries, which by design refuses test rows.
    """
    outcomes, rows = [], []
    for q in queries.itertuples():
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
        credited = None
        if q.qtype == "wrong_time":
            credited = bool(not predicted and outcome.sound_detected and outcome.action_detected)
        rows.append({"query_id": q.query_id, "clip_id": q.clip_id, "qtype": q.qtype, "text": q.text,
                     "predicted": _fmt_intervals(predicted), "expected": _fmt_intervals(expected),
                     "n_results": len(predicted),
                     "matched": len(pair_one_to_one(predicted, expected, 0.5)),
                     "credited_empty": credited})
    return outcomes, rows


def _detection_table(indexes, events: pd.DataFrame, cfg) -> pd.DataFrame:
    """Recognition accuracy per class: events vs GT over all clips, paired per clip (tIoU >= 0.5).

    Predictions from every clip count (a gunshot found on a bark clip is a false
    detection); GT for a sound class exists only on clips whose asset has that class.
    """
    rows = []
    for label in DETECTION_CLASSES:
        n_pred = n_gt = n_matched = 0
        for clip_id, index in indexes.items():
            pred = [(e.start, e.end) for e in class_events(index, label, cfg)]
            gt = _intervals(events, clip_id, label)
            d = event_detection_metrics(pred, gt)
            n_pred, n_gt, n_matched = n_pred + d["n_pred"], n_gt + d["n_gt"], n_matched + d["n_matched"]
        precision = n_matched / n_pred if n_pred else float("nan")
        recall = n_matched / n_gt if n_gt else float("nan")
        if math.isnan(precision) or math.isnan(recall):
            f1 = float("nan")
        else:
            f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        rows.append({"class": label, "precision": precision, "recall": recall, "f1": f1,
                     "n_pred": n_pred, "n_gt": n_gt, "n_matched": n_matched, "n_clips": len(indexes)})
    return pd.DataFrame(rows)


def _timing_table(indexes) -> pd.DataFrame:
    """Per-clip inference time plus mean and std rows."""
    keys = ["decode_s", "clap_s", "xclip_s", "total_s"]
    rows = [{"clip_id": cid, **{k: ix.timings.get(k, float("nan")) for k in keys}, "device": ix.device}
            for cid, ix in indexes.items()]
    table = pd.DataFrame(rows, columns=["clip_id"] + keys + ["device"])
    device = ", ".join(sorted(set(table["device"]))) if len(table) else ""
    summary = [{"clip_id": "mean", **{k: table[k].mean() for k in keys}, "device": device},
               {"clip_id": "std", **{k: table[k].std(ddof=0) for k in keys}, "device": device}]
    return pd.concat([table, pd.DataFrame(summary)], ignore_index=True)


def _headline_table(per_query: pd.DataFrame, events: pd.DataFrame, indexes, refine: bool) -> pd.DataFrame:
    """The scope's paired test: what each method returned on the doc_overlap / doc_wrongtime clips."""
    rows = []
    for asset in HEADLINE_ASSETS:
        for suffix in HEADLINE_SUFFIXES:
            clip_id = f"test_{asset}_{suffix}"
            if clip_id not in indexes:
                continue
            label = "gunshot" if asset.startswith("gun") else "dog_bark"
            for method in METHODS:
                q = per_query[(per_query["query_id"] == f"{clip_id}__0") & (per_query["method"] == method)
                              & (per_query["refine"] == refine)]
                if q.empty:
                    continue
                q = q.iloc[0]
                correct = q["matched"] >= 1 if q["qtype"] == "positive" else q["n_results"] == 0
                rows.append({"clip_id": clip_id, "method": method, "query": q["text"], "qtype": q["qtype"],
                             "gt_sound": _fmt_intervals(_intervals(events, clip_id, label)),
                             "gt_door_closing": _fmt_intervals(_intervals(events, clip_id, "door_closing")),
                             "returned": q["predicted"] or NO_MATCH, "correct": bool(correct)})
    return pd.DataFrame(rows, columns=["clip_id", "method", "query", "qtype", "gt_sound",
                                       "gt_door_closing", "returned", "correct"])


def _setup_table(root: str, cfg: AppConfig, clips: pd.DataFrame, queries: pd.DataFrame,
                 indexes) -> pd.DataFrame:
    """Key/value facts for the summary: models, device, frozen settings, data counts."""
    cal_path = os.path.join(root, "configs", "calibration.json")
    calibration = json.load(open(cal_path)) if os.path.exists(cal_path) else {}
    devices = sorted({ix.device for ix in indexes.values() if ix.device})
    rows = [("CLAP model", cfg.clap_model), ("X-CLIP model", cfg.xclip_model),
            ("device", ", ".join(devices) or "unknown"),
            ("calibration frozen at", calibration.get("frozen_at", "n/a")),
            ("calibration split", calibration.get("split_used", "n/a")),
            ("CLAP padding", cfg.clap_padding), ("action score mode", cfg.action_score_mode),
            ("silence trimming", cfg.trim_silence), ("silence floor (dBFS)", cfg.silence_floor_db),
            ("motion gate", cfg.motion_gate),
            ("sound-boundary refinement (frozen)", cfg.refine_sound_boundaries),
            ("baseline threshold", cfg.baseline_threshold)]
    for label in DETECTION_CLASSES:
        c = cfg.classes[label]
        rows.append((f"{label} threshold / norm", f"{c.threshold:.3f} / [{c.norm_lo:.3f}, {c.norm_hi:.3f}]"
                                                  + ("" if c.calibrated else " (not calibrated)")))
    rows.append(("clips", len(clips)))
    rows.append(("queries", len(queries)))
    for qtype, n in queries.groupby("qtype").size().items():
        rows.append((f"queries: {qtype}", int(n)))
    return pd.DataFrame(rows, columns=["setting", "value"])


def evaluate(root: str, indexer, cfg: AppConfig, split: str = "test") -> dict:
    """Run both methods (refine on/off) on one split with the given frozen cfg.

    Returns DataFrames "metrics", "per_query", "detection", "timing", "headline",
    "setup", plus "context" (root, cfg, indexes) used for the figures and summary.
    """
    clips, events, queries = load_manifest(root)
    clips = clips[clips["split"] == split]
    queries = queries[queries["split"] == split]
    events = events[events["clip_id"].isin(clips["clip_id"])]
    indexes = index_split(indexer, clips, split, root)

    metric_rows, per_query_rows = [], []
    refine_order = [cfg.refine_sound_boundaries, not cfg.refine_sound_boundaries]
    for method in METHODS:
        for refine in refine_order:
            run_cfg = with_overrides(cfg, refine_sound_boundaries=refine)
            outcomes, rows = run_split_queries(indexes, queries, events, run_cfg, method)
            metric_rows.append({"method": method, "refine": refine, **compute_query_metrics(outcomes)})
            per_query_rows += [{"method": method, "refine": refine, **r} for r in rows]
    per_query = pd.DataFrame(per_query_rows)
    return {
        "metrics": pd.DataFrame(metric_rows),
        "per_query": per_query,
        "detection": _detection_table(indexes, events, cfg),
        "timing": _timing_table(indexes),
        "headline": _headline_table(per_query, events, indexes, cfg.refine_sound_boundaries),
        "setup": _setup_table(root, cfg, clips, queries, indexes),
        "context": {"root": root, "cfg": cfg, "indexes": indexes, "split": split},
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_headline(root, indexes, cfg, out_path: str) -> None:
    """Gated scores, thresholds, detected events, GT and the returned result for the gun_B doc pair."""
    _, events, queries = load_manifest(root)
    clip_ids = [f"test_gun_B_{s}" for s in HEADLINE_SUFFIXES]
    fig = Figure(figsize=(12, 7))
    for row, clip_id in enumerate(clip_ids):
        ax = fig.add_subplot(len(clip_ids), 1, row + 1)
        if clip_id not in indexes:
            ax.text(0.5, 0.5, f"{clip_id} not indexed", ha="center", transform=ax.transAxes)
            continue
        index = indexes[clip_id]
        for label, color, y in (("gunshot", "tab:red", -0.08), ("door_closing", "tab:green", -0.16)):
            ax.plot(index.grid, gated_norm_scores(index, label, cfg), color=color, label=f"{label} (gated)")
            ax.axhline(cfg.classes[label].threshold, color=color, ls="--", lw=0.8)
            for e in class_events(index, label, cfg):  # detected events as bars below the curves
                ax.plot([e.start, e.end], [y, y], color=color, lw=6, solid_capstyle="butt")
        for s, e in _intervals(events, clip_id, "gunshot"):
            ax.axvspan(s, e, color="tab:red", alpha=0.15)
        for s, e in _intervals(events, clip_id, "door_closing"):
            ax.axvspan(s, e, color="tab:green", alpha=0.1)
        q = queries[queries["query_id"] == f"{clip_id}__0"]
        title = clip_id
        if not q.empty:
            response = search(index, q.iloc[0]["text"], cfg, "overlap")
            for r in response.get("results", []):
                ax.axvline(r["sound"]["start"], color="black", lw=1.5)
                ax.annotate("result", (r["sound"]["start"], 1.02), fontsize=8)
            title += f' — "{q.iloc[0]["text"]}" → {len(response.get("results", []))} result(s)'
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-0.25, 1.1)
        ax.set_xlim(0, index.duration)
        ax.legend(loc="upper left", fontsize=8)
    ax.set_xlabel("seconds (shaded = ground truth; dashed = threshold; bars = detected events)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)


def plot_fmr_by_type(metrics: pd.DataFrame, out_path: str) -> None:
    """Grouped bars: false-match rate per negative query type, for each method/refine row."""
    types = ["fmr_wrong_time", "fmr_absent_sound", "fmr_absent_action"]
    fig = Figure(figsize=(9, 4))
    ax = fig.add_subplot()
    width = 0.8 / max(1, len(metrics))
    x = np.arange(len(types))
    for i, row in enumerate(metrics.itertuples()):
        values = [np.nan_to_num(getattr(row, t), nan=0.0) for t in types]
        ax.bar(x + i * width, values, width, label=f"{row.method} (refine {'on' if row.refine else 'off'})")
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(["wrong time", "absent sound", "absent action"])
    ax.set_ylabel("false-match rate")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("False-match rate by negative query type (lower is better)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)


# ---------------------------------------------------------------------------
# summary.md and results/
# ---------------------------------------------------------------------------

def _fmt(value) -> str:
    """Numbers with 3 decimals; nan/None -> 'n/a'."""
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return "n/a" if math.isnan(value) else f"{value:.3f}"
    text = str(value)
    return "n/a" if text.lower() == "nan" else text


def _md_table(df: pd.DataFrame) -> str:
    """A simple Markdown table (no extra packages needed)."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(_fmt(v).replace("|", "/") for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([header, sep] + body)


def _plan_section(start_pattern: str) -> str:
    """Text of a PLAN.md section (from the heading to the next '---' or '## '), heading excluded."""
    if not PLAN_PATH.exists():
        return "See PLAN.md."
    text = PLAN_PATH.read_text()
    match = re.search(start_pattern + r"[^\n]*\n(.*?)(?=\n---|\n## |\Z)", text, re.S)
    return match.group(1).strip() if match else "See PLAN.md."


MAIN_METRIC_COLUMNS = ["method", "refine", "positive_retrieval", "false_match_rate", "fmr_wrong_time",
                       "fmr_absent_sound", "fmr_absent_action", "instance_precision", "instance_recall",
                       "instance_f1", "credited_empty_count", "credited_empty_wrong_time"]


def write_summary_md(frames: dict, cfg: AppConfig, out_path: str) -> None:
    """Write results/summary.md: setup, headline, metrics, accuracy, timing, deviations, limitations."""
    metrics = frames["metrics"]
    chosen = metrics[metrics["refine"] == cfg.refine_sound_boundaries]
    other = metrics[metrics["refine"] != cfg.refine_sound_boundaries]
    cols = [c for c in MAIN_METRIC_COLUMNS if c in metrics.columns]
    refine_word = lambda flag: "on" if flag else "off"
    parts = [
        "# Video Moment Search — evaluation results (test split)",
        "",
        "All settings were chosen on the validation clips (notebook 03) and frozen in `configs/calibration.json` "
        "before this evaluation. Nothing was tuned on the test clips.",
        "",
        "## Setup",
        _md_table(frames["setup"]),
        "",
        "## Headline pair (the scope document's paired test)",
        "Main query on the `doc_overlap` clip (sound during the closing → one result expected) and the "
        "`doc_wrongtime` clip (sound after the closing → \"No match found.\" expected).",
        "",
        _md_table(frames["headline"]) if len(frames["headline"]) else "_Headline clips not found._",
        "",
        "## Main metrics",
        f"Frozen setting — sound-boundary refinement **{refine_word(cfg.refine_sound_boundaries)}**:",
        "",
        _md_table(chosen[cols]),
        "",
        f"Same frozen thresholds with refinement **{refine_word(not cfg.refine_sound_boundaries)}** (for comparison):",
        "",
        _md_table(other[cols]),
        "",
        "Positive retrieval = positive queries with ≥ 1 correct result (tIoU ≥ 0.5). False-match rate = negative queries "
        "that returned anything. Instance precision/recall count one-to-one matches at tIoU ≥ 0.5. "
        "Credited empty = wrong-time queries that correctly returned nothing although both the sound and every door "
        "closing were detected.",
        "",
        "![False-match rate by type](figures/fmr_by_type.png)",
        "",
        "![Headline pair](figures/headline.png)",
        "",
        "## Recognition accuracy (events vs ground truth, tIoU ≥ 0.5)",
        _md_table(frames["detection"]),
        "",
        "## Inference time (seconds per 30-s clip)",
        _md_table(frames["timing"]),
        "",
        "## Deviations from the scope",
        _plan_section(r"### Deviations from the scope document"),
        "",
        "## Limitations",
        _plan_section(r"## 15\. Limitations"),
        "",
        "## How to reproduce",
        "Run the Colab notebooks in order: `01_prepare_data` (data + door check) → `02_model_check` → "
        "`03_calibrate` (val only, writes `configs/calibration.json`) → `04_evaluate` (this report) → `05_demo` (web app).",
        "",
    ]
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    Path(out_path).write_text("\n".join(parts))


def write_results(frames: dict, out_dir: str = "results") -> None:
    """Write every table, both figures and summary.md into out_dir, then zip the folder.

    The zip ends up inside the folder (results/results.zip, ignored by git). It is
    built in a temp folder first so it never tries to include itself.
    """
    figures = os.path.join(out_dir, "figures")
    os.makedirs(figures, exist_ok=True)
    for name in ("metrics", "per_query", "detection", "timing", "headline"):
        frames[name].to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    plot_fmr_by_type(frames["metrics"], os.path.join(figures, "fmr_by_type.png"))
    ctx = frames["context"]
    plot_headline(ctx["root"], ctx["indexes"], ctx["cfg"], os.path.join(figures, "headline.png"))
    write_summary_md(frames, ctx["cfg"], os.path.join(out_dir, "summary.md"))
    out = os.path.abspath(out_dir)
    zip_path = os.path.join(out, "results.zip")
    if os.path.exists(zip_path):
        os.remove(zip_path)  # never zip an old zip
    with tempfile.TemporaryDirectory() as tmp:
        built = shutil.make_archive(os.path.join(tmp, "results"), "zip",
                                    root_dir=os.path.dirname(out), base_dir=os.path.basename(out))
        shutil.move(built, zip_path)
