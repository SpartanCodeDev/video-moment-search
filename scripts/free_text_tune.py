"""Choose the free-text decision rule on the VALIDATION clips (never on test).

    python scripts/free_text_tune.py [cache_dir]

Tries every combination of: competitor list (the small background list vs a broad everyday-sound
vocabulary), "query must beat every competitor" (top-1) on/off, p_min, z_min and the text-similarity
cut-off that drops competitors which mean the same as the query. For each it counts, on the 10 val
clips with the free-text queries "a gunshot" and "a dog barking": hits (top result on the real sound)
and false alarms (a confident result where that sound never happens). The demo video is shown for
information only. Prints the best rules; the chosen one goes into configs/config.yaml (free_text).
"""
import copy
import dataclasses
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.free_text_check import (CLIP_QUERIES, PICTURE_QUERIES, confident, overlaps)  # noqa: E402
from vms.calibrate import load_manifest  # noqa: E402
from vms.config import load_config  # noqa: E402
from vms.free_search import free_search  # noqa: E402
from vms.indexer import Indexer  # noqa: E402

SOUND_VOCAB = ["silence", "people talking", "music", "background noise", "wind blowing", "traffic",
               "a crowd of people", "a dog barking", "a cat meowing", "a bird singing", "a rooster crowing",
               "a cow mooing", "a baby crying", "people laughing", "people clapping", "a man shouting",
               "footsteps", "a door slamming", "knocking on a door", "glass breaking", "a gunshot",
               "an explosion", "fireworks", "thunder", "rain", "ocean waves", "running water", "a car engine",
               "a car horn", "a siren", "a train", "a helicopter", "an airplane", "a motorcycle", "church bells",
               "a phone ringing", "a clock ticking", "typing on a keyboard", "a whistle", "drums", "a guitar",
               "a piano", "an alarm", "a vacuum cleaner", "a chainsaw", "hammering", "a crowd cheering"]
PICTURE_VOCAB = ["a still scene where nothing happens", "people talking", "an empty room", "a landscape",
                 "text on a screen", "a person walking", "a car on a road", "a train", "an airplane", "a bird",
                 "a dog", "a cat", "a chicken", "a building", "a church", "the sky", "the sea",
                 "a crowd of people", "a door", "a city street", "a forest", "a person's face", "a kitchen"]


def variants(base: dict):
    for vocab, top1, p_min, z_min, similar in itertools.product(
            ("small", "broad"), (False, True), (0.0, 0.3, 0.5), (None, 1.0, 2.0, 3.0), (0.85,)):
        if vocab == "small" and top1:
            continue
        free = copy.deepcopy(base)
        if vocab == "broad":
            free["sound_background"], free["picture_background"] = SOUND_VOCAB, PICTURE_VOCAB
        free.update(require_top1=top1, p_min=p_min, z_min=z_min, similar_text=similar)
        yield f"{vocab:5s} top1 {'y' if top1 else 'n'} p {p_min:.1f} z {'off' if z_min is None else f'{z_min:.1f}'} sim {similar:.1f}", free


def main(cache_dir: str = "/content/vms_cache") -> None:
    cfg = load_config(os.path.join(ROOT, "configs", "config.yaml"), os.path.join(ROOT, "configs", "calibration.json"))
    indexer = Indexer(cfg, cache_dir=cache_dir)
    indexer.load_models()
    enc = indexer.text_encoders()
    clips, events, _ = load_manifest(ROOT)
    val = [(c["clip_id"], indexer.index_video(os.path.join(ROOT, c["path"]))) for _, c in clips[clips["split"] == "val"].iterrows()]
    import json
    meta_path = os.path.join(ROOT, "data", "demo", "demo_documentary.json")
    demo = None
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        demo = (meta, indexer.index_video(os.path.join(ROOT, "data", "demo", meta["video"])))

    rows = []
    for name, free in variants(cfg.free_text):
        c = dataclasses.replace(cfg, free_text=free)
        hit = pos = fa = neg = 0
        for clip_id, index in val:
            for query, label in CLIP_QUERIES.items():
                truth = events[(events["clip_id"] == clip_id) & (events["label"] == label)]
                found = confident(free_search(index, query, c, enc, "sound")["results"])
                if len(truth):
                    pos += 1
                    hit += bool(found) and any(overlaps(found[0]["start"], found[0]["end"], float(e["start"]), float(e["end"]))
                                               for _, e in truth.iterrows())
                else:
                    neg += 1
                    fa += bool(found)
        d_hit = d_pos = d_fa = d_neg = 0
        if demo:
            meta, index = demo
            scenes = {s["key"]: s for s in meta["scenes"]}
            asks = [(q, "sound", s["key"]) for s in meta["scenes"] for q in s["queries"]]
            asks += [(q, "picture", k) for q, k in PICTURE_QUERIES.items()] + [(q, "sound", None) for q in meta["absent_queries"]]
            for q, mode, key in asks:
                found = confident(free_search(index, q, c, enc, mode)["results"])
                if key is None:
                    d_neg += 1
                    d_fa += bool(found)
                else:
                    d_pos += 1
                    s = scenes[key]
                    d_hit += bool(found) and overlaps(found[0]["start"], found[0]["end"], s["start"], s["end"])
        rows.append((hit - fa + d_hit - d_fa, name, f"val {hit}/{pos} fa {fa}/{neg} | demo {d_hit}/{d_pos} fa {d_fa}/{d_neg}"))
    rows.sort(key=lambda r: -r[0])
    for score, name, text in rows:
        print(f"{name} | {text}")


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
