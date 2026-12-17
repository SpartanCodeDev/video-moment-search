"""Diagnose free-text search on the demo video: one line per query.

For the windows inside the expected scene and outside it: best softmax probability, best z-score,
share of windows where the query beats every vocabulary word (top-1), and the vocabulary words that win
most often inside the scene. Uses the broad vocabulary from scripts/free_text_tune.py.
"""
import collections
import copy
import dataclasses
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.free_text_check import PICTURE_QUERIES  # noqa: E402
from scripts.free_text_tune import PICTURE_VOCAB, SOUND_VOCAB  # noqa: E402
from vms.config import load_config  # noqa: E402
from vms.free_search import _normalize_rows, free_scores  # noqa: E402
from vms.indexer import Indexer  # noqa: E402


def main(cache_dir: str = "/content/vms_cache") -> None:
    cfg = load_config(os.path.join(ROOT, "configs", "config.yaml"), os.path.join(ROOT, "configs", "calibration.json"))
    free = copy.deepcopy(cfg.free_text)
    free["sound_background"], free["picture_background"] = SOUND_VOCAB, PICTURE_VOCAB
    cfg = dataclasses.replace(cfg, free_text=free)
    indexer = Indexer(cfg, cache_dir=cache_dir)
    indexer.load_models()
    enc = indexer.text_encoders()
    meta = json.load(open(os.path.join(ROOT, "data", "demo", "demo_documentary.json")))
    index = indexer.index_video(os.path.join(ROOT, "data", "demo", meta["video"]))
    grid = np.asarray(index.grid)
    scenes = {s["key"]: s for s in meta["scenes"]}
    asks = [(q, "sound", s["key"]) for s in meta["scenes"] for q in s["queries"]]
    asks += [(q, "picture", k) for q, k in PICTURE_QUERIES.items()] + [(q, "sound", None) for q in meta["absent_queries"]]
    for q, kind, key in asks:
        encoder = enc.clap if kind == "sound" else enc.xclip
        sc = free_scores(index, q, kind, encoder, cfg)
        inside = np.zeros(len(grid), bool) if key is None else (grid >= scenes[key]["start"]) & (grid < scenes[key]["end"])
        vocab = SOUND_VOCAB if kind == "sound" else PICTURE_VOCAB
        emb = _normalize_rows(index.audio_emb if kind == "sound" else index.video_emb)
        winners = np.argmax(emb @ _normalize_rows(encoder.embed_text(vocab)).T, axis=1)

        def part(mask):
            if not mask.any():
                return "-"
            return (f"p {sc['prob'][mask].max():.2f} z {sc['z'][mask].max():.1f} top1 {sc['top1'][mask].mean():.2f} "
                    f"cos {sc['cos'][mask].max():.3f}")
        common = collections.Counter(vocab[w] for w in winners[inside]).most_common(3) if inside.any() else []
        print(f"{q} [{kind}, {key or 'absent'}] IN {part(inside)} | OUT {part(~inside)} | wins in scene: "
              + ", ".join(f"{w} {n}" for w, n in common))
    # where does each scene's sound sit in the whole vocabulary?
    for key, s in scenes.items():
        m = (grid >= s["start"]) & (grid < s["end"])
        emb = _normalize_rows(index.audio_emb)[m]
        ranks = collections.Counter(SOUND_VOCAB[w] for w in np.argmax(emb @ _normalize_rows(enc.clap.embed_text(SOUND_VOCAB)).T, axis=1))
        print(f"scene {key}: sound winners " + ", ".join(f"{w} {n}" for w, n in ranks.most_common(4)))


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
