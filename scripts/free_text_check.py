"""Check free-text search (type any sound, jump to it) with real models.

    python scripts/free_text_check.py            # needs the models (Colab GPU), data/clips and data/demo

Two checks, both written to results/free_text.csv and results/free_text_summary.md:
1. Demo video (data/demo/demo_documentary.mp4): every scene's queries must put a result
   inside that scene at rank 1; sounds that are not in the video must give no confident result.
2. Test clips: "a gunshot" and "a dog barking" typed as free text on the 19 test clips.
   Hit = the top result overlaps a real event of that sound; false alarm = a confident
   result on a clip where that sound never happens.
"""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vms.calibrate import load_manifest  # noqa: E402
from vms.config import load_config  # noqa: E402
from vms.free_search import free_search  # noqa: E402
from vms.indexer import Indexer  # noqa: E402

CLIP_QUERIES = {"a gunshot": "gunshot", "a dog barking": "dog_bark"}
PICTURE_QUERIES = {"an airplane": "fighter_jet", "a church tower": "church_bells", "a subway train": "subway_door",
                   "a chicken": "rooster"}


def overlaps(a_start, a_end, b_start, b_end) -> bool:
    return a_start < b_end and b_start < a_end


def confident(results: list[dict]) -> list[dict]:
    return [r for r in results if r["strength"] in ("strong", "likely")]


def demo_rows(indexer, encoders, cfg) -> list[dict]:
    meta_path = os.path.join(ROOT, "data", "demo", "demo_documentary.json")
    if not os.path.exists(meta_path):
        print("No demo video: run scripts/make_demo_video.py first. Skipping the demo check.")
        return []
    meta = json.load(open(meta_path))
    index = indexer.index_video(os.path.join(ROOT, "data", "demo", meta["video"]))
    scenes = {s["key"]: s for s in meta["scenes"]}
    asks = [(q, "sound", s["key"]) for s in meta["scenes"] for q in s["queries"]]
    asks += [(q, "picture", key) for q, key in PICTURE_QUERIES.items()]
    asks += [(q, "sound", None) for q in meta["absent_queries"]]
    rows = []
    for query, mode, key in asks:
        out = free_search(index, query, cfg, encoders, mode)
        found = confident(out["results"])
        top = found[0] if found else None
        if key is None:
            ok = top is None
        else:
            s = scenes[key]
            ok = top is not None and overlaps(top["start"], top["end"], s["start"], s["end"])
        rows.append({"check": "demo", "clip": meta["video"], "query": query, "mode": mode,
                     "expected": key or "nothing", "top_start": top and round(top["start"], 2),
                     "top_end": top and round(top["end"], 2), "confidence": top and round(top["confidence"], 3),
                     "strength": top and top["strength"], "n_results": len(found), "correct": ok})
    return rows


def clip_rows(indexer, encoders, cfg) -> list[dict]:
    clips, events, _ = load_manifest(ROOT)
    rows = []
    for _, clip in clips[clips["split"] == "test"].iterrows():
        index = indexer.index_video(os.path.join(ROOT, clip["path"]))
        for query, label in CLIP_QUERIES.items():
            truth = events[(events["clip_id"] == clip["clip_id"]) & (events["label"] == label)]
            found = confident(free_search(index, query, cfg, encoders, "sound")["results"])
            top = found[0] if found else None
            present = len(truth) > 0
            if present:
                ok = top is not None and any(overlaps(top["start"], top["end"], float(e["start"]), float(e["end"]))
                                             for _, e in truth.iterrows())
            else:
                ok = top is None
            rows.append({"check": "test_clips", "clip": clip["clip_id"], "query": query, "mode": "sound",
                         "expected": label if present else "nothing", "top_start": top and round(top["start"], 2),
                         "top_end": top and round(top["end"], 2), "confidence": top and round(top["confidence"], 3),
                         "strength": top and top["strength"], "n_results": len(found), "correct": ok})
    return rows


def summary(df: pd.DataFrame) -> str:
    lines = ["# Free-text search check", ""]
    for check, part in df.groupby("check", sort=False):
        pos, neg = part[part["expected"] != "nothing"], part[part["expected"] == "nothing"]
        lines.append(f"## {check}")
        if len(pos):
            lines.append(f"- Found the right moment at rank 1: {int(pos['correct'].sum())}/{len(pos)}")
        if len(neg):
            lines.append(f"- No confident result when the thing is absent: {int(neg['correct'].sum())}/{len(neg)}")
        lines.append("")
    lines.append("| check | clip | query | mode | expected | top result | strength | correct |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        top = "-" if pd.isna(r["top_start"]) else f"{r['top_start']:.2f}-{r['top_end']:.2f} s"
        lines.append(f"| {r['check']} | {r['clip']} | {r['query']} | {r['mode']} | {r['expected']} | {top} "
                     f"| {r['strength'] if isinstance(r['strength'], str) else '-'} | {'yes' if r['correct'] else 'NO'} |")
    return "\n".join(lines) + "\n"


def main(cache_dir: str = "/content/vms_cache") -> pd.DataFrame:
    cfg = load_config(os.path.join(ROOT, "configs", "config.yaml"), os.path.join(ROOT, "configs", "calibration.json"))
    indexer = Indexer(cfg, cache_dir=cache_dir)
    indexer.load_models()
    encoders = indexer.text_encoders()
    df = pd.DataFrame(demo_rows(indexer, encoders, cfg) + clip_rows(indexer, encoders, cfg))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "results", "free_text.csv"), index=False)
    text = summary(df)
    with open(os.path.join(ROOT, "results", "free_text_summary.md"), "w") as f:
        f.write(text)
    print(text)
    return df


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
