"""Tests for vms/evaluate.py with a synthetic manifest and a fake indexer (no models, offline)."""
import importlib.util
import os
import re

import numpy as np
import pandas as pd
import pytest

from vms import data_prep
from vms import evaluate as ev
from vms.config import load_config, with_class_overrides
from vms.events import grid_times
from vms.types import VideoIndex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "configs", "config.yaml")
ANN = {"fps": 30, "closing_start_frame": 123, "closing_end_frame": 200,
       "opening_start_frame": 46, "opening_end_frame": 110}
SOUND = {"test_gun_B_doc_overlap": (24.1, 24.4), "test_gun_B_doc_wrongtime": (27.1, 27.4),
         "val_gun_A_pos_08.0": (8.0, 8.3)}


@pytest.fixture
def cfg():
    c = load_config(CONFIG, None)
    for label in ("dog_bark", "gunshot", "door_closing"):
        c = with_class_overrides(c, label, norm_lo=0.0, norm_hi=1.0, threshold=0.5)
    return c


def _index(clip_id):
    """Gunshot scored where the sound is, door scored during both GT closings, gates set accordingly."""
    grid = grid_times(30.0, 0.25)
    closing = ((grid >= 7.8) & (grid <= 10.367)) | ((grid >= 23.8) & (grid <= 26.367))
    gun = np.zeros(len(grid))
    if clip_id in SOUND:
        s, e = SOUND[clip_id]
        gun[(grid >= s) & (grid <= e)] = 0.9
    return VideoIndex(video_id=clip_id, duration=30.0, step=0.25, grid=grid.tolist(),
                      raw_scores={"gunshot": gun.tolist(), "dog_bark": [0.0] * len(grid),
                                  "door_closing": np.where(closing, 0.8, 0.1).tolist(),
                                  "person_waving": [0.0] * len(grid)},
                      audio_db=np.where(gun > 0, -10.0, -200.0).tolist(),
                      motion=np.where(closing, 5.0, 0.0).tolist(),
                      timings={"decode_s": 1.0, "clap_s": 2.0, "xclip_s": 3.0, "total_s": 6.0}, device="cpu")


class FakeIndexer:
    def __init__(self):
        self.indexed = []

    def index_video(self, path, video_id=None, progress=None, use_cache=True):
        clip_id = os.path.basename(path)[:-4]
        self.indexed.append(clip_id)
        return _index(clip_id)


@pytest.fixture
def root(tmp_path):
    """A tiny manifest: 3 test clips (+1 val clip that must be ignored)."""
    manifest = tmp_path / "data" / "manifest"
    manifest.mkdir(parents=True)
    clips = pd.DataFrame([
        {"clip_id": cid, "split": cid.split("_")[0], "path": f"data/clips/{cid}.mp4", "source_family": "door_r211",
         "audio_ids": "" if cid == "test_door_silent" else "_".join(cid.split("_")[1:3]),
         "planned_onsets": "", "duration": 30.0}
        for cid in ["test_gun_B_doc_overlap", "test_gun_B_doc_wrongtime", "test_door_silent", "val_gun_A_pos_08.0"]])
    rows = []
    for cid in clips["clip_id"]:
        rows += [{**r, "clip_id": cid} for r in data_prep.door_ground_truth(ANN)]
        if cid in SOUND:
            rows.append({"clip_id": cid, "event_id": "gt-snd-0", "label": "gunshot", "kind": "sound",
                         "start": SOUND[cid][0], "end": SOUND[cid][1], "method": "measured_waveform"})
    events = pd.DataFrame(rows, columns=data_prep.EVENT_COLUMNS)
    queries = data_prep.generate_queries(clips, events)
    clips.to_csv(manifest / "clips.csv", index=False)
    events.to_csv(manifest / "events.csv", index=False)
    queries.to_csv(manifest / "queries.csv", index=False)
    return str(tmp_path)


def test_evaluate_frames(root, cfg):
    indexer = FakeIndexer()
    frames = ev.evaluate(root, indexer, cfg)
    assert "val_gun_A_pos_08.0" not in indexer.indexed               # test split only
    assert sorted(indexer.indexed) == ["test_door_silent", "test_gun_B_doc_overlap", "test_gun_B_doc_wrongtime"]
    m = frames["metrics"]
    assert len(m) == 4 and list(zip(m["method"], m["refine"])) == [
        ("overlap", True), ("overlap", False), ("baseline", True), ("baseline", False)]
    for col in ("positive_retrieval", "false_match_rate", "fmr_wrong_time", "instance_f1", "credited_empty_count"):
        assert col in m.columns
    overlap = m.iloc[0]
    assert overlap["positive_retrieval"] == 1.0 and overlap["false_match_rate"] == 0.0
    assert overlap["credited_empty_count"] == 1
    pq = frames["per_query"]
    assert len(pq) == 4 * 8 and set(pq["clip_id"]) == {"test_gun_B_doc_overlap", "test_gun_B_doc_wrongtime",
                                                       "test_door_silent"}
    for col in ("method", "refine", "query_id", "qtype", "text", "predicted", "expected", "n_results", "matched",
                "credited_empty"):
        assert col in pq.columns
    det = frames["detection"].set_index("class")
    assert det.loc["gunshot", "n_gt"] == 2 and det.loc["gunshot", "recall"] == 1.0
    assert det.loc["door_closing", "n_gt"] == 6 and det.loc["door_closing", "f1"] == 1.0
    t = frames["timing"]
    assert list(t["clip_id"])[-2:] == ["mean", "std"] and t.iloc[-2]["total_s"] == 6.0
    h = frames["headline"]
    assert set(h["clip_id"]) == {"test_gun_B_doc_overlap", "test_gun_B_doc_wrongtime"}
    ov = h[(h["clip_id"] == "test_gun_B_doc_overlap") & (h["method"] == "overlap")].iloc[0]
    assert ov["correct"] and ov["returned"].startswith("24.1")
    wt = h[(h["clip_id"] == "test_gun_B_doc_wrongtime") & (h["method"] == "overlap")].iloc[0]
    assert wt["correct"] and wt["returned"] == "No match found."
    assert "calibration frozen at" in set(frames["setup"]["setting"])


def test_write_results_creates_everything(root, cfg, tmp_path):
    frames = ev.evaluate(root, FakeIndexer(), cfg)
    out = tmp_path / "results"
    ev.write_results(frames, str(out))
    for name in ("metrics.csv", "per_query.csv", "detection.csv", "timing.csv", "headline.csv", "summary.md",
                 "figures/headline.png", "figures/fmr_by_type.png", "results.zip"):
        assert (out / name).exists() and (out / name).stat().st_size > 0, name
    ev.write_results(frames, str(out))                                  # second run: zip is rebuilt, not nested
    import zipfile
    names = zipfile.ZipFile(out / "results.zip").namelist()
    assert "results/summary.md" in names and not any(n.endswith(".zip") for n in names)


def test_summary_md(root, cfg, tmp_path):
    frames = ev.evaluate(root, FakeIndexer(), cfg)
    path = tmp_path / "summary.md"
    ev.write_summary_md(frames, cfg, str(path))
    text = path.read_text()
    for section in ("## Setup", "## Headline pair", "## Main metrics", "## Recognition accuracy",
                    "## Inference time", "## Deviations from the scope", "## Limitations", "## How to reproduce"):
        assert section in text
    assert "X-CLIP may confuse opening with closing" in text            # PLAN §15 copied verbatim
    assert "Silence trimming/gating" in text                             # PLAN §1 deviations
    assert re.search(r"\bnan\b", text, re.IGNORECASE) is None         # nan shown as "n/a"


def test_fmt_values():
    assert ev._fmt(float("nan")) == "n/a" and ev._fmt(None) == "n/a"
    assert ev._fmt(0.12345) == "0.123" and ev._fmt(3) == "3" and ev._fmt(True) == "yes"


def test_script_refuses_without_calibration(tmp_path):
    spec = importlib.util.spec_from_file_location("evaluate_script", os.path.join(ROOT, "scripts", "evaluate.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit) as exc:
        module.main(["--root", str(tmp_path)])
    assert "calibration.json is missing" in str(exc.value.code)
