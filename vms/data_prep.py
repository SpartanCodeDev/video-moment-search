"""Data preparation for Video Moment Search (task T01, PLAN.md §9).

What this module builds, step by step:
1. Downloads 4 public files from Wikimedia Commons (1 door video, 3 sound files).
2. Turns the 9.1-s door video into a 30-s silent clip where the door closes at 7.8 s and 23.8 s.
3. Cuts single sounds (dog barks, gunshots) out of the sound files ("assets").
4. Mixes those sounds onto the silent door clip at planned times -> 29 test clips.
5. Writes ground truth (when each sound / door closing really happens) and the search queries.

All times are float seconds on the playback clock (PLAN §3).
"""

from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import pandas as pd
import requests
import soundfile as sf
from matplotlib.figure import Figure  # object-oriented API: no GUI backend needed
from PIL import Image, ImageDraw

from vms import ffmpeg_utils as ff

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SR = 48000            # audio sample rate used everywhere
FPS = 30              # output video frame rate
SIZE = 480            # output video width = height
OUT_FRAMES = 900      # 30.000 s at 30 fps
TARGETS = (7.8, 23.8)  # where the door starts closing in the output clip

SOURCES: dict = {
    "door": {"title": "R211_Door_Closing.webm", "file": "door_r211.webm"},
    "gunshots": {"title": "Gunshots_8.ogg", "file": "gunshots_8.ogg"},
    "bark1": {"title": "Barking_of_a_dog.ogg", "file": "barking_of_a_dog.ogg"},
    "bark2": {"title": "Barking_of_a_dog_2.ogg", "file": "barking_of_a_dog_2.ogg"},
}
USER_AGENT = "VideoMomentSearch/0.1 (university deep learning project; Google Colab)"

# asset_id -> (source key, segment index, class label)   (PLAN §9.1)
ASSET_SPECS = {
    "bark_A": ("bark1", 0, "dog_bark"),
    "bark_B": ("bark2", 0, "dog_bark"),
    "gun_A": ("gunshots", 0, "gunshot"),
    "gun_B": ("gunshots", 1, "gunshot"),
}
# The first part of an asset id tells us its class ("gun_B" -> "gunshot").
ASSET_PREFIX_LABEL = {"bark": "dog_bark", "gun": "gunshot"}
OTHER_SOUND = {"dog_bark": "gunshot", "gunshot": "dog_bark"}

DOOR_CLIP_ID = "test_door_silent"
SOURCE_FAMILY = "door_r211"
EVENT_COLUMNS = ["clip_id", "event_id", "label", "kind", "start", "end", "method"]
CLIP_COLUMNS = ["clip_id", "split", "path", "source_family", "audio_ids",
                "planned_onsets", "duration"]
QUERY_COLUMNS = ["query_id", "clip_id", "split", "text", "sound_label",
                 "action_label", "qtype", "expected_event_ids"]


# ---------------------------------------------------------------------------
# Folder layout
# ---------------------------------------------------------------------------

def data_paths(root: str) -> dict:
    """Return the standard data folders under the repo root (PLAN §2)."""
    data = os.path.join(root, "data")
    return {
        "raw": os.path.join(data, "raw"),
        "work": os.path.join(data, "work"),
        "assets": os.path.join(data, "assets"),
        "clips": os.path.join(data, "clips"),
        "manifest": os.path.join(data, "manifest"),
        "annotations": os.path.join(data, "annotations"),
    }


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------------------
# Download & provenance
# ---------------------------------------------------------------------------

def download_sources(raw_dir: str) -> list[str]:
    """Download the 4 source files into raw_dir. Return the files still missing.

    Files that already exist (size > 0) are skipped, so re-running is cheap.
    A failed download only prints a message: the user can upload the file by hand.
    """
    _ensure_dir(raw_dir)
    missing = []
    for src in SOURCES.values():
        path = os.path.join(raw_dir, src["file"])
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{src['title']}"
        try:
            resp = requests.get(url, headers={"User-Agent": USER_AGENT},
                                timeout=60, allow_redirects=True)
            resp.raise_for_status()
            # Write to a temp name first so a half-written file never looks "done".
            with open(path + ".part", "wb") as f:
                f.write(resp.content)
            os.replace(path + ".part", path)
            print(f"Downloaded {src['title']} -> {path}")
        except (requests.RequestException, OSError):
            print(f"Could not download {src['title']}. Upload it manually as "
                  f"data/raw/{src['file']} "
                  f"(page: https://commons.wikimedia.org/wiki/File:{src['title']})")
            missing.append(src["file"])
    return missing


def _strip_html(text: str) -> str:
    """Remove HTML tags and squeeze whitespace (Commons metadata is HTML)."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text or "")).strip()


def fetch_license_info(out_path: str) -> dict:
    """Ask the Commons API for license/author of every source; save as JSON.

    Never crashes: on any error every field becomes "unknown" and we print a warning.
    """
    info = {key: {"title": src["title"],
                  "page_url": f"https://commons.wikimedia.org/wiki/File:{src['title']}",
                  "file_url": "unknown", "license": "unknown",
                  "artist": "unknown", "description": "unknown"}
            for key, src in SOURCES.items()}
    titles = "|".join(f"File:{src['title']}" for src in SOURCES.values())
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={"action": "query", "prop": "imageinfo",
                    "iiprop": "url|extmetadata", "format": "json", "titles": titles},
            headers={"User-Agent": USER_AGENT}, timeout=60)
        resp.raise_for_status()
        pages = resp.json()["query"]["pages"].values()
        # The API returns titles with spaces instead of underscores.
        by_title = {p.get("title", "").replace(" ", "_"): p for p in pages}
        for key, src in SOURCES.items():
            page = by_title.get(f"File:{src['title']}")
            if not page or "imageinfo" not in page:
                print(f"Warning: no license info returned for {src['title']}")
                continue
            ii = page["imageinfo"][0]
            meta = ii.get("extmetadata", {})
            info[key].update({
                "page_url": ii.get("descriptionurl", info[key]["page_url"]),
                "file_url": ii.get("url", "unknown"),
                "license": _strip_html(meta.get("LicenseShortName", {}).get("value", "unknown")),
                "artist": _strip_html(meta.get("Artist", {}).get("value", "unknown")),
                "description": _strip_html(meta.get("ImageDescription", {}).get("value", "unknown")),
            })
    except Exception as exc:  # network, JSON or key errors: keep "unknown" values
        print(f"Warning: could not fetch license info ({exc}). Writing 'unknown' values.")
    _ensure_dir(os.path.dirname(out_path) or ".")
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2)
    return info


# ---------------------------------------------------------------------------
# Door: find the closing motion, then build the 30-s edit
# ---------------------------------------------------------------------------

def motion_energy(frames: np.ndarray) -> np.ndarray:
    """How much the picture changes from one frame to the next.

    e[0] = 0; e[i] = mean |gray_i - gray_{i-1}|, gray = mean of R, G, B.
    """
    energy = np.zeros(len(frames), dtype=np.float32)
    prev = None
    for i, frame in enumerate(frames):
        gray = frame.astype(np.float32).mean(axis=2)
        if prev is not None:
            energy[i] = np.abs(gray - prev).mean()
        prev = gray
    return energy


def suggest_door_segments(energy: np.ndarray, rel_thresh: float = 0.25,
                          merge_gap: int = 5, min_len: int = 5) -> list[tuple[int, int]]:
    """Find runs of frames where the door is moving. Returns half-open [start, end) runs."""
    if len(energy) == 0 or energy.max() <= 0:
        return []
    smooth = np.convolve(energy, np.ones(3) / 3, mode="same")  # 3-frame moving average
    moving = smooth > rel_thresh * smooth.max()
    runs = _runs_of_true(moving)
    # Merge runs separated by small gaps (a brief pause is still the same motion).
    merged: list[list[int]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= merge_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged if e - s >= min_len]


def _runs_of_true(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) index runs where mask is True."""
    runs, start = [], None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def suggest_door_annotation(segments: list[tuple[int, int]]) -> dict:
    """Turn motion runs into a door annotation: the LAST run is the closing.

    closing_end_frame = run end = the first frame after the motion,
    i.e. the first fully closed frame (PLAN §9.2).
    """
    if not segments:
        raise ValueError("No door motion found; enter the frames by hand.")
    closing = segments[-1]
    opening = segments[-2] if len(segments) >= 2 else None
    return {
        "fps": FPS,
        "closing_start_frame": int(closing[0]),
        "closing_end_frame": int(closing[1]),
        "opening_start_frame": int(opening[0]) if opening else None,
        "opening_end_frame": int(opening[1]) if opening else None,
        "note": "auto-suggested",
    }


def save_motion_plot(energy, segments, path: str) -> None:
    """Plot motion energy per frame with the suggested motion runs shaded."""
    fig = Figure(figsize=(10, 3))
    ax = fig.add_subplot()
    ax.plot(np.arange(len(energy)), energy, lw=1)
    for start, end in segments:
        ax.axvspan(start, end, color="orange", alpha=0.3)
    ax.set_xlabel("frame index (30 fps)")
    ax.set_ylabel("motion energy")
    ax.set_title("Door motion (shaded = suggested motion runs)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def save_contact_sheet(frames, first: int, last: int, path: str,
                       cols: int = 8, tile: int = 160) -> None:
    """Save a grid of every frame in [first, last], each labelled with index and time."""
    first, last = max(0, first), min(len(frames) - 1, last)
    indices = list(range(first, last + 1))
    rows = max(1, math.ceil(len(indices) / cols))
    sheet = Image.new("RGB", (cols * tile, rows * tile), "white")
    draw = ImageDraw.Draw(sheet)
    for n, idx in enumerate(indices):
        x, y = (n % cols) * tile, (n // cols) * tile
        sheet.paste(Image.fromarray(frames[idx]).resize((tile, tile)), (x, y))
        label = f"f{idx}  {idx / FPS:.3f}s"
        draw.rectangle([x, y, x + tile, y + 14], fill="black")
        draw.text((x + 3, y + 1), label, fill="yellow")
    sheet.save(path)


def door_frame_map(n_src: int, closing_start_frame: int, out_frames: int = 900,
                   fps: int = 30, targets=(7.8, 23.8)) -> np.ndarray:
    """For each output frame, the index of the source frame to show (PLAN §9.2).

    Copy j of the source starts at output frame offset_j, chosen so that source
    frame `closing_start_frame` lands exactly on round(target_j * fps).
    Before copy 1 we hold source frame 0; between and after copies we hold the
    last source frame (the door is closed there).
    """
    if not 0 <= closing_start_frame < n_src:
        raise ValueError(f"closing_start_frame {closing_start_frame} is outside 0..{n_src - 1}")
    offsets = [round(t * fps) - closing_start_frame for t in targets]
    if any(off < 0 for off in offsets):
        raise ValueError(f"Copy would start before frame 0 (offsets {offsets}).")
    for a, b in zip(offsets, offsets[1:]):
        if a + n_src > b:
            raise ValueError(f"Copies overlap (offsets {offsets}, {n_src} source frames).")

    mapping = np.full(out_frames, n_src - 1, dtype=np.int64)  # default: last frame
    mapping[:offsets[0]] = 0                                     # before copy 1: first frame
    for off in offsets:
        end = min(off + n_src, out_frames)                       # last copy may be cut
        if off < out_frames:
            mapping[off:end] = np.arange(end - off)
    return mapping


def door_ground_truth(ann: dict, fps: int = 30, targets=(7.8, 23.8)) -> list[dict]:
    """events.csv rows for the door (clip_id is left empty for the caller to fill).

    closing_end_frame is the first fully closed frame, so the closing lasts
    (closing_end_frame - closing_start_frame) / fps seconds.
    """
    a = ann["closing_start_frame"]
    rows = []
    for j, target in enumerate(targets):
        rows.append({"clip_id": "", "event_id": f"gt-door-{j}", "label": "door_closing",
                     "kind": "action", "start": float(target),
                     "end": target + (ann["closing_end_frame"] - a) / fps,
                     "method": "frame_annotation"})
    if ann.get("opening_start_frame") is not None and ann.get("opening_end_frame") is not None:
        for j, target in enumerate(targets):
            rows.append({"clip_id": "", "event_id": f"gt-open-{j}", "label": "door_opening",
                         "kind": "aux",
                         "start": target + (ann["opening_start_frame"] - a) / fps,
                         "end": target + (ann["opening_end_frame"] - a) / fps,
                         "method": "frame_annotation"})
    return rows


def build_door_frames(raw_dir: str, ann: dict) -> np.ndarray:
    """Decode the door source and rearrange it into the 900-frame (30 s) edit."""
    src = ff.decode_video_rgb(os.path.join(raw_dir, SOURCES["door"]["file"]), FPS, SIZE)
    mapping = door_frame_map(len(src), ann["closing_start_frame"], OUT_FRAMES, FPS, TARGETS)
    return src[mapping]


def load_door_annotation(root: str) -> dict | None:
    """The planner's confirmed annotation if present, else the notebook's work copy, else None."""
    paths = data_paths(root)
    for folder in (paths["annotations"], paths["work"]):
        path = os.path.join(folder, "door_source.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def door_clip_path(root: str) -> str:
    return os.path.join(data_paths(root)["clips"], f"{DOOR_CLIP_ID}.mp4")


def build_door_clip(root: str, ann: dict) -> str:
    """Write data/clips/test_door_silent.mp4 (door edit + silent audio). Returns its path."""
    ff.require_tools()
    paths = data_paths(root)
    _ensure_dir(paths["clips"])
    frames = build_door_frames(paths["raw"], ann)
    silence = np.zeros(int(round(OUT_FRAMES / FPS * SR)), dtype=np.float32)
    out = door_clip_path(root)
    ff.encode_video_with_audio(frames, FPS, silence, SR, out)
    return out


def run_door_suggest(root: str) -> dict:
    """Decode the door source, save plot + contact sheets, save and return the suggestion."""
    ff.require_tools()
    paths = data_paths(root)
    _ensure_dir(paths["work"])
    frames = ff.decode_video_rgb(os.path.join(paths["raw"], SOURCES["door"]["file"]), FPS, SIZE)
    energy = motion_energy(frames)
    segments = suggest_door_segments(energy)
    save_motion_plot(energy, segments, os.path.join(paths["work"], "motion.png"))
    ann = suggest_door_annotation(segments)
    save_contact_sheet(frames, ann["closing_start_frame"] - 10, ann["closing_end_frame"] + 10,
                       os.path.join(paths["work"], "closing_sheet.png"))
    if ann["opening_start_frame"] is not None:
        save_contact_sheet(frames, ann["opening_start_frame"] - 10, ann["opening_end_frame"] + 10,
                           os.path.join(paths["work"], "opening_sheet.png"))
    with open(os.path.join(paths["work"], "door_source.json"), "w") as f:
        json.dump(ann, f, indent=2)
    print(f"Source frames: {len(frames)}   motion runs: {segments}")
    print(json.dumps(ann, indent=2))
    return ann


# ---------------------------------------------------------------------------
# Sound assets
# ---------------------------------------------------------------------------

def rms_db(x: np.ndarray, sr: int, frame: float = 0.01) -> np.ndarray:
    """Loudness per non-overlapping frame in dB: 20*log10(rms + 1e-10).

    A last partial frame is zero-padded so the end of the sound is not lost.
    """
    n = int(round(frame * sr))
    count = math.ceil(len(x) / n) if len(x) else 0
    padded = np.zeros(count * n, dtype=np.float64)
    padded[:len(x)] = x
    rms = np.sqrt((padded.reshape(count, n) ** 2).mean(axis=1))
    return 20 * np.log10(rms + 1e-10)


def find_segments(x, sr, db_below_peak: float = 30.0, min_gap: float = 0.15,
                  min_len: float = 0.03, frame: float = 0.01) -> list[tuple[float, float]]:
    """Find sounds in a recording: frames within `db_below_peak` dB of the loudest frame.

    Runs separated by less than `min_gap` s are merged; runs shorter than
    `min_len` s are dropped. Returns (start, end) in seconds, in time order.
    """
    db = rms_db(x, sr, frame)
    if len(db) == 0:
        return []
    loud = db >= db.max() - db_below_peak
    segments: list[list[float]] = []
    for start, end in _runs_of_true(loud):
        t0, t1 = start * frame, min(end * frame, len(x) / sr)
        if segments and t0 - segments[-1][1] < min_gap:
            segments[-1][1] = t1
        else:
            segments.append([t0, t1])
    return [(s, e) for s, e in segments if e - s >= min_len]


def cut_asset(x, sr, seg, pre: float = 0.02, post: float = 0.05, max_len: float = 1.0,
              fade: float = 0.01) -> np.ndarray:
    """Cut one sound out of a recording, add short fades, normalize the peak to -3 dBFS."""
    start = max(0, int(round((seg[0] - pre) * sr)))
    end = min(len(x), int(round((seg[1] + post) * sr)))
    end = min(end, start + int(round(max_len * sr)))
    piece = np.array(x[start:end], dtype=np.float32)
    # Short fades avoid clicks at the cut points.
    n_fade = min(int(round(fade * sr)), len(piece) // 2)
    if n_fade > 0:
        ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
        piece[:n_fade] *= ramp
        piece[-n_fade:] *= ramp[::-1]
    peak = np.abs(piece).max() if len(piece) else 0.0
    if peak > 0:
        piece *= 0.708 / peak  # 0.708 ≈ -3 dBFS
    return piece


def build_assets(raw_dir: str, assets_dir: str, manifest_dir: str, work_dir: str) -> dict:
    """Cut the 4 sound assets (bark_A/B, gun_A/B), save WAVs + assets.json + assets.png."""
    for d in (assets_dir, manifest_dir, work_dir):
        _ensure_dir(d)
    decoded: dict[str, np.ndarray] = {}
    info, plot_data = {}, []
    for asset_id, (source_key, seg_index, label) in ASSET_SPECS.items():
        if source_key not in decoded:
            decoded[source_key] = ff.decode_audio_mono(
                os.path.join(raw_dir, SOURCES[source_key]["file"]), SR)
        x = decoded[source_key]
        segments = find_segments(x, SR)
        if len(segments) <= seg_index:
            raise RuntimeError(
                f"{SOURCES[source_key]['file']} has {len(segments)} sound segment(s); "
                f"{asset_id} needs segment {seg_index}. Check that the right file was downloaded.")
        seg = segments[seg_index]
        piece = cut_asset(x, SR, seg)
        sf.write(os.path.join(assets_dir, f"{asset_id}.wav"), piece, SR, subtype="FLOAT")
        # The audible part of the cut = its largest segment; used to place sounds exactly.
        inner = max(find_segments(piece, SR), key=lambda s: s[1] - s[0])
        info[asset_id] = {"label": label, "source_key": source_key, "segment_index": seg_index,
                          "duration": len(piece) / SR,
                          "onset_offset": inner[0], "offset_offset": inner[1]}
        plot_data.append((asset_id, x, seg, len(piece) / SR))
    with open(os.path.join(manifest_dir, "assets.json"), "w") as f:
        json.dump(info, f, indent=2)
    _save_assets_plot(plot_data, os.path.join(work_dir, "assets.png"))
    return info


def _save_assets_plot(plot_data, path: str) -> None:
    """One row per asset: the source waveform with the cut region shaded."""
    fig = Figure(figsize=(10, 2.2 * len(plot_data)))
    for i, (asset_id, x, seg, dur) in enumerate(plot_data):
        ax = fig.add_subplot(len(plot_data), 1, i + 1)
        ax.plot(np.arange(len(x)) / SR, x, lw=0.5)
        cut_start = max(0.0, seg[0] - 0.02)
        ax.axvspan(cut_start, cut_start + dur, color="orange", alpha=0.3)
        ax.set_title(f"{asset_id}: cut {cut_start:.3f}–{cut_start + dur:.3f} s")
        ax.set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(path, dpi=90)


# ---------------------------------------------------------------------------
# Clips, ground truth, queries
# ---------------------------------------------------------------------------

def clip_specs() -> list[dict]:
    """The 29 clips of PLAN §9.4 (10 val + 19 test)."""
    val = [("pos_08.0", [8.0]), ("pos_24.6", [24.6]), ("two", [8.3, 24.3]),
           ("neg_12.0", [12.0]), ("neg_27.6", [27.6])]
    test = [("doc_overlap", [24.1]), ("doc_wrongtime", [27.1]), ("pos_07.9", [7.9]),
            ("pos_08.9", [8.9]), ("pos_24.9", [24.9]), ("two", [8.5, 24.5]),
            ("neg_02.5", [2.5]), ("neg_15.0", [15.0]), ("neg_20.0", [20.0])]
    specs = []
    for split, assets, suffixes in (("val", ["bark_A", "gun_A"], val),
                                    ("test", ["bark_B", "gun_B"], test)):
        for asset_id in assets:
            for suffix, onsets in suffixes:
                specs.append({"clip_id": f"{split}_{asset_id}_{suffix}", "split": split,
                              "asset_id": asset_id, "onsets": list(onsets)})
    specs.append({"clip_id": DOOR_CLIP_ID, "split": "test", "asset_id": None, "onsets": []})
    return specs


def place_sounds(n_samples: int, sr: int, asset: np.ndarray, onsets: list[float],
                 onset_offset: float) -> np.ndarray:
    """Silent track of n_samples with `asset` added so its AUDIBLE onset hits each onset.

    The asset begins onset_offset seconds before it becomes audible, so we start
    it that much earlier.
    """
    track = np.zeros(n_samples, dtype=np.float32)
    for onset in onsets:
        start = int(round((onset - onset_offset) * sr))
        if start < 0 or start >= n_samples:
            raise ValueError(f"Onset {onset} s does not fit in the clip.")
        end = min(n_samples, start + len(asset))
        track[start:end] += asset[:end - start]
    return np.clip(track, -1.0, 1.0)


def measure_sound_intervals(audio: np.ndarray, sr: int, planned_onsets: list[float],
                            asset_duration: float,
                            db_below_peak: float = 30.0) -> list[tuple[float, float]]:
    """Measure where each placed sound really is in decoded audio (ground truth).

    Around each planned onset we look at [onset - 0.5, onset + asset_duration + 0.5]
    and keep 10 ms frames within `db_below_peak` dB of that window's peak.
    """
    frame_len = int(round(0.01 * sr))
    intervals = []
    for onset in planned_onsets:
        w0 = max(0, int(round((onset - 0.5) * sr)))
        w1 = min(len(audio), int(round((onset + asset_duration + 0.5) * sr)))
        db = rms_db(audio[w0:w1], sr, 0.01)
        loud = np.flatnonzero(db >= db.max() - db_below_peak)
        start = (w0 + loud[0] * frame_len) / sr
        end = min((w0 + (loud[-1] + 1) * frame_len) / sr, len(audio) / sr)
        intervals.append((start, end))
    return intervals


def _rel(root: str, path: str) -> str:
    """Path relative to the repo root, with forward slashes (stored in CSVs)."""
    return os.path.relpath(path, root).replace(os.sep, "/")


def build_clips(root: str) -> None:
    """Build all 29 clips, measure sound ground truth, write clips.csv + events.csv."""
    ff.require_tools()
    paths = data_paths(root)
    _ensure_dir(paths["manifest"])
    ann = load_door_annotation(root)
    if ann is None:
        raise RuntimeError("No door annotation found. Run notebook 01 first.")
    door_path = door_clip_path(root)
    if not os.path.exists(door_path):
        build_door_clip(root, ann)
    with open(os.path.join(paths["manifest"], "assets.json")) as f:
        assets = json.load(f)
    n_samples = int(round(OUT_FRAMES / FPS * SR))
    door_rows = door_ground_truth(ann, FPS, TARGETS)

    clip_rows, event_rows = [], []
    for spec in clip_specs():
        clip_id, asset_id = spec["clip_id"], spec["asset_id"]
        out = os.path.join(paths["clips"], f"{clip_id}.mp4")
        sound_rows = []
        if asset_id is not None:
            meta = assets[asset_id]
            wav, _ = sf.read(os.path.join(paths["assets"], f"{asset_id}.wav"), dtype="float32")
            track = place_sounds(n_samples, SR, wav, spec["onsets"], meta["onset_offset"])
            ff.mux_audio(door_path, track, SR, out)
            sound_rows = _measure_clip_sounds(out, spec, meta)
        for row in door_rows + sound_rows:
            event_rows.append({**row, "clip_id": clip_id})
        clip_rows.append({
            "clip_id": clip_id, "split": spec["split"], "path": _rel(root, out),
            "source_family": SOURCE_FAMILY, "audio_ids": asset_id or "",
            "planned_onsets": ";".join(str(t) for t in spec["onsets"]),
            "duration": float(ff.ffprobe_json(out)["format"]["duration"]),
        })
        print(f"built {clip_id}")
    pd.DataFrame(clip_rows, columns=CLIP_COLUMNS).to_csv(
        os.path.join(paths["manifest"], "clips.csv"), index=False)
    pd.DataFrame(event_rows, columns=EVENT_COLUMNS).to_csv(
        os.path.join(paths["manifest"], "events.csv"), index=False)


def _measure_clip_sounds(clip_path: str, spec: dict, meta: dict) -> list[dict]:
    """Measure sound GT on the FINAL encoded mp4 and check it matches the plan."""
    audio = ff.decode_audio_mono(clip_path, SR)
    intervals = measure_sound_intervals(audio, SR, spec["onsets"], meta["duration"])
    rows = []
    for k, ((start, end), planned) in enumerate(zip(intervals, spec["onsets"])):
        if abs(start - planned) > 0.03:
            raise RuntimeError(f"{spec['clip_id']}: measured onset {start:.3f} s is more than "
                               f"0.03 s from the planned {planned} s.")
        rows.append({"event_id": f"gt-snd-{k}", "label": meta["label"], "kind": "sound",
                     "start": start, "end": end, "method": "measured_waveform"})
    return rows


# Phrasings rotated through deterministically so the query parser gets exercised.
SOUND_PHRASES = {
    "gunshot": ["the gunshot sound", "a gunshot", "the sound of a gunshot", "gunfire"],
    "dog_bark": ["the dog bark", "a dog barking", "the sound of a dog barking", "the barking dog"],
}
ACTION_PHRASES = {
    "door_closing": ["the door closes", "the door is closing", "the doors close", "the door shuts"],
    "person_waving": ["a person waves", "someone waving", "the person waving"],
}
COMMANDS = ["Find", "Show me", "Where is", "Find me", "Search for", "Locate"]
CONNECTORS = ["while", "when"]


def _query_text(n: int, sound: str, action: str) -> str:
    """The n-th query sentence; different counters give a varied but fixed mix."""
    sounds, actions = SOUND_PHRASES[sound], ACTION_PHRASES[action]
    return (f"{COMMANDS[n % len(COMMANDS)]} {sounds[n % len(sounds)]} "
            f"{CONNECTORS[n % 2]} {actions[(n // 2) % len(actions)]}")


def _split_list(value) -> list[str]:
    """'a;b' -> ['a', 'b']; empty / NaN -> []."""
    if not isinstance(value, str) or value == "":
        return []
    return value.split(";")


def _overlap(a_start, a_end, b_start, b_end) -> float:
    return min(a_end, b_end) - max(a_start, b_start)


def generate_queries(clips: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Build the evaluation queries of PLAN §9.5 (3 per sound clip, 2 for the silent clip)."""
    rows, n = [], 0

    def add(clip, number, sound, action, qtype, expected):
        nonlocal n
        rows.append({"query_id": f"{clip['clip_id']}__{number}", "clip_id": clip["clip_id"],
                     "split": clip["split"], "text": _query_text(n, sound, action),
                     "sound_label": sound, "action_label": action, "qtype": qtype,
                     "expected_event_ids": ";".join(expected)})
        n += 1

    for _, clip in clips.iterrows():
        ev = events[events["clip_id"] == clip["clip_id"]]
        asset_ids = _split_list(clip["audio_ids"])
        if not asset_ids:  # the silent door clip
            add(clip, 0, "gunshot", "door_closing", "absent_sound", [])
            add(clip, 1, "dog_bark", "door_closing", "absent_sound", [])
            continue
        label = ASSET_PREFIX_LABEL[asset_ids[0].split("_")[0]]
        sounds = ev[ev["kind"] == "sound"]
        doors = ev[ev["label"] == "door_closing"]
        expected = [s["event_id"] for _, s in sounds.iterrows()
                    if any(_overlap(s["start"], s["end"], d["start"], d["end"]) > 0
                           for _, d in doors.iterrows())]
        add(clip, 0, label, "door_closing", "positive" if expected else "wrong_time", expected)
        add(clip, 1, OTHER_SOUND[label], "door_closing", "absent_sound", [])
        add(clip, 2, label, "person_waving", "absent_action", [])
    return pd.DataFrame(rows, columns=QUERY_COLUMNS)


def verify_clips(root: str) -> pd.DataFrame:
    """Check every clip with ffprobe: H.264 + AAC, 30.0 s, 30 fps, 48 kHz audio."""
    clips = pd.read_csv(os.path.join(data_paths(root)["manifest"], "clips.csv"),
                        keep_default_na=False)
    rows = []
    for _, clip in clips.iterrows():
        probe = ff.ffprobe_json(os.path.join(root, clip["path"]))
        video = [s for s in probe["streams"] if s["codec_type"] == "video"]
        audio = [s for s in probe["streams"] if s["codec_type"] == "audio"]
        num, den = (video[0]["avg_frame_rate"].split("/") if video else ("0", "1"))
        fps = float(num) / float(den) if float(den) else 0.0
        row = {"clip_id": clip["clip_id"],
               "h264": bool(video) and video[0]["codec_name"] == "h264",
               "aac": bool(audio) and audio[0]["codec_name"] == "aac",
               "duration": float(probe["format"]["duration"]),
               "fps": fps,
               "audio_sr": int(audio[0]["sample_rate"]) if audio else 0}
        row["ok"] = (row["h264"] and row["aac"] and abs(row["duration"] - 30.0) <= 0.05
                     and abs(fps - 30.0) < 0.01 and row["audio_sr"] == 48000)
        rows.append(row)
    table = pd.DataFrame(rows)
    bad = table[~table["ok"]]
    if len(bad):
        raise RuntimeError("Clip check failed for:\n" + bad.to_string(index=False))
    return table


def save_waveform_overview(root: str, clip_ids: list[str], path: str) -> None:
    """Plot each clip's decoded audio with GT sounds (orange) and door closings (green) shaded."""
    paths = data_paths(root)
    clips = pd.read_csv(os.path.join(paths["manifest"], "clips.csv"), keep_default_na=False)
    events = pd.read_csv(os.path.join(paths["manifest"], "events.csv"), keep_default_na=False)
    fig = Figure(figsize=(12, 2.2 * len(clip_ids)))
    for i, clip_id in enumerate(clip_ids):
        ax = fig.add_subplot(len(clip_ids), 1, i + 1)
        clip_path = clips.loc[clips["clip_id"] == clip_id, "path"].iloc[0]
        audio = ff.decode_audio_mono(os.path.join(root, clip_path), SR)
        ax.plot(np.arange(len(audio)) / SR, audio, lw=0.5, color="black")
        for _, ev in events[events["clip_id"] == clip_id].iterrows():
            if ev["kind"] == "sound":
                ax.axvspan(ev["start"], ev["end"], color="orange", alpha=0.5)
            elif ev["label"] == "door_closing":
                ax.axvspan(ev["start"], ev["end"], color="green", alpha=0.2)
        ax.set_xlim(0, OUT_FRAMES / FPS)
        ax.set_title(f"{clip_id}  (orange = sound GT, green = door closing GT)")
    ax.set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
