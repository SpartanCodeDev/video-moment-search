"""Free-text search (T21): type ANY description and find the matching moments.

How it works, in short:
- At index time we stored one CLAP embedding per audio window and one X-CLIP embedding per video window.
- At query time we embed the text, compare it with every window (cosine), and turn the cosines
  into a probability by a softmax against a few "background" prompts (silence, music, ...).
- A window counts only if its probability is high AND it stands out from the rest of this video (z-score).
- Runs of such windows become events; for "<sound> while <picture>" the same overlap rule as the
  calibrated search is used.

This module never changes the calibrated path (vms/search.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vms.config import AppConfig
from vms.events import active_runs
from vms.matcher import match_events
from vms.query import clean_text
from vms.types import Event, VideoIndex

CONNECTORS = ("while", "when", "during")
COMMANDS = ["find me", "find", "show me", "show", "search for", "search",
            "where is", "where's", "locate", "play", "jump to"]
ARTICLES = ("the", "a", "an")
SIMILAR_BACKGROUND = 0.85       # a background prompt this close to the query is dropped (it IS the query)
GUESS_GAP_S = 2.0               # best guesses are at least this far apart
MAX_GUESSES = 3
WEAK_MESSAGE = "No clear match — these are the closest moments."
NO_MATCH = "No match found."
OLD_INDEX_MESSAGE = "This video was analysed with an older version; please analyse it again."
EMPTY_MESSAGE = "Type what you are looking for, e.g. 'fighter jet engine' or 'gunshot while the door closes'."


@dataclass(frozen=True)
class FreeQuery:
    """A parsed free-text query. kind is "sound", "picture" or "both"."""
    text: str
    kind: str
    sound_text: str | None
    picture_text: str | None


# ---------------------------------------------------------------- parsing

def _strip_command(text: str) -> str:
    """Remove one leading command phrase, longest first ('find me' before 'find')."""
    for cmd in sorted(COMMANDS, key=len, reverse=True):
        if text == cmd:
            return ""
        if text.startswith(cmd + " "):
            return text[len(cmd) + 1:]
    return text


def _strip_article(words: list[str]) -> list[str]:
    return words[1:] if words and words[0] in ARTICLES else words


def _clean_part(words: list[str]) -> str:
    """'the sound of a jet engine' -> 'jet engine'; 'the engine noise' -> 'engine'."""
    words = _strip_article(words)
    if words[:2] in (["sound", "of"], ["noise", "of"]):
        words = _strip_article(words[2:])
    if words and words[-1] in ("sound", "sounds", "noise"):
        words = words[:-1]
    return " ".join(words)


def parse_free_query(text: str, mode_hint: str = "auto") -> FreeQuery | None:
    """Parse a free-text query, or None if there is nothing to search for."""
    words = _strip_command(clean_text(text or "")).split()
    if not words:
        return None
    full = " ".join(words)
    positions = [i for i, w in enumerate(words) if w in CONNECTORS]
    if len(positions) == 1:
        cut = positions[0]
        sound, picture = _clean_part(words[:cut]), _clean_part(words[cut + 1:])
        if not sound or not picture:
            return None
        return FreeQuery(text=full, kind="both", sound_text=sound, picture_text=picture)
    part = _clean_part(words)
    if not part:
        return None
    if mode_hint == "picture":
        return FreeQuery(text=full, kind="picture", sound_text=None, picture_text=part)
    return FreeQuery(text=full, kind="sound", sound_text=part, picture_text=None)


# ---------------------------------------------------------------- scores

def _normalize_rows(m: np.ndarray) -> np.ndarray:
    """L2-normalize each row (rows of zeros stay zero)."""
    m = np.asarray(m, dtype=np.float64)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


def _embeddings(index: VideoIndex, kind: str) -> np.ndarray:
    emb = index.audio_emb if kind == "sound" else index.video_emb
    if emb is None:
        raise ValueError(OLD_INDEX_MESSAGE)
    return emb


def free_scores(index: VideoIndex, query_text: str, kind: str, encoder, cfg: AppConfig) -> dict:
    """Per grid point: {"prob", "z", "cos"} (numpy arrays) for one query part of one modality.

    kind is "sound" (index.audio_emb, CLAP) or "picture" (index.video_emb, X-CLIP);
    `encoder` has embed_text(list[str]) -> (T, D) and logit_scale.
    """
    if kind not in ("sound", "picture"):
        raise ValueError(f"kind must be 'sound' or 'picture', not '{kind}'")
    emb = _normalize_rows(_embeddings(index, kind))
    free = cfg.free_text
    q = query_text
    prompts = [f"the sound of {q}", q] if kind == "sound" else [q, f"a video of {q}"]
    query_vec = _normalize_rows(_normalize_rows(encoder.embed_text(prompts)).mean(axis=0))

    # Background prompts the query is compared against; one that is (almost) the query itself is useless.
    background = list(free["sound_background" if kind == "sound" else "picture_background"])
    bg_vecs = _normalize_rows(encoder.embed_text(background)) if background else np.zeros((0, len(query_vec)))
    similar = float(free.get("similar_text", SIMILAR_BACKGROUND))
    keep = [i for i in range(len(background)) if float(bg_vecs[i] @ query_vec) <= similar]
    bg_vecs = bg_vecs[keep]

    cos = emb @ query_vec
    bg_cos = emb @ bg_vecs.T
    # top1: the query describes this window better than every other description in the vocabulary
    top1 = cos > (bg_cos.max(axis=1) if bg_cos.shape[1] else -np.inf)
    logits = float(encoder.logit_scale) * np.column_stack([cos, bg_cos])
    logits -= logits.max(axis=1, keepdims=True)         # numerical safety
    probs = np.exp(logits)
    prob = probs[:, 0] / probs.sum(axis=1)

    allowed = np.ones(len(cos), dtype=bool)             # windows that may contain the thing
    if kind == "sound" and len(index.audio_db) == len(cos):
        allowed = np.asarray(index.audio_db) >= cfg.silence_floor_db
        prob = np.where(allowed, prob, 0.0)

    # Robust z-score against the WHOLE video (median and MAD of all windows): a moment must stand out
    # from the rest of this video. Using only the gated-in windows would compare a lone sound on a
    # silent track with itself (no contrast at all). Gated-out windows get z = 0.
    median = np.median(cos)
    mad = np.median(np.abs(cos - median))
    z = np.where(allowed, (cos - median) / (1.4826 * mad + 1e-6), 0.0)
    return {"prob": prob, "z": z, "cos": cos, "top1": top1 & allowed}


# ---------------------------------------------------------------- events and results

def _events(scores: dict, label: str, index: VideoIndex, cfg: AppConfig) -> list[tuple[Event, float]]:
    """(event, peak z) for each maximal run of active bins; bins and ids exactly as vms.events.scores_to_events."""
    free = cfg.free_text
    prob, z = scores["prob"], scores["z"]
    active = prob >= free["p_min"]
    if free.get("z_min") is not None:                   # optional: must stand out from the rest of this video
        active &= z >= free["z_min"]
    if free.get("require_top1"):
        active &= scores["top1"]
    # Close short gaps (a jet roar that dips for half a second is still one moment); gap in seconds.
    gap_bins = int(round(float(free.get("merge_gap_s", 0.0)) / index.step))
    if gap_bins > 0:
        runs = active_runs(active)
        for (f1, l1), (f2, l2) in zip(runs, runs[1:]):
            if f2 - l1 - 1 <= gap_bins:
                active[l1 + 1:f2] = True
    out = []
    for first, last in active_runs(active):
        start = max(0.0, float(index.grid[first]) - index.step / 2)
        end = min(float(index.duration), float(index.grid[last]) + index.step / 2)
        if end <= start:
            continue
        event = Event(event_id=f"{label}-{len(out):03d}", label=label, start=start, end=end,
                      score=float(prob[first:last + 1].max()))
        out.append((event, float(z[first:last + 1].max())))
    return out


def _strength(confidence: float, peak_z: float, cfg: AppConfig) -> str:
    free = cfg.free_text
    z_ok = free.get("strong_z") is None or peak_z >= free["strong_z"]
    return "strong" if confidence >= free["strong_p"] and z_ok else "likely"


def _best_guesses(prob: np.ndarray, index: VideoIndex, floor: float = 0.0) -> list[dict]:
    """Up to 3 local maxima of prob (above `floor`), at least 2 s apart, highest first, as weak results."""
    n = len(prob)
    peaks = [k for k in range(n) if prob[k] > max(0.0, floor)
             and (k == 0 or prob[k] >= prob[k - 1]) and (k == n - 1 or prob[k] >= prob[k + 1])]
    chosen: list[int] = []
    for k in sorted(peaks, key=lambda k: (-prob[k], k)):
        if all(abs(index.grid[k] - index.grid[j]) >= GUESS_GAP_S for j in chosen):
            chosen.append(k)
        if len(chosen) == MAX_GUESSES:
            break
    guesses = []
    for k in chosen:
        t = float(index.grid[k])
        guesses.append({"start": max(0.0, t - 0.5), "end": min(float(index.duration), t + 0.5),
                        "confidence": float(prob[k]), "strength": "weak",
                        "sound": None, "action": None, "overlap": None})
    return guesses


def _lane(label: str, kind: str, prob: np.ndarray, events: list[Event], cfg: AppConfig) -> dict:
    return {"label": label, "display": label, "kind": kind, "threshold": float(cfg.free_text["p_min"]),
            "scores": [round(float(p), 4) for p in prob], "events": [e.to_dict() for e in events]}


def free_search(index: VideoIndex, text: str, cfg: AppConfig, encoders, mode_hint: str = "auto") -> dict:
    """Answer a free-text query on an indexed video (see the module docstring).

    encoders has attributes `clap` and `xclip` (anything with embed_text and logit_scale).
    Raises ValueError for an index without embeddings (analysed by an older version).
    """
    query = parse_free_query(text, mode_hint)
    if query is None:
        raise ValueError(EMPTY_MESSAGE)
    used = [k for k in ("sound", "picture") if (query.kind in (k, "both"))]
    for kind in used:
        _embeddings(index, kind)                         # fail early with the "analyse again" message

    parts = {"sound": query.sound_text, "picture": query.picture_text}
    encoder_of = {"sound": encoders.clap, "picture": encoders.xclip}
    scores = {k: free_scores(index, parts[k], k, encoder_of[k], cfg) for k in used}
    found = {k: _events(scores[k], parts[k], index, cfg) for k in used}
    peak_z = {e.event_id: z for k in used for e, z in found[k]}
    events = {k: [e for e, _ in found[k]] for k in used}

    results: list[dict] = []
    if query.kind == "both":
        for m in match_events(events["sound"], events["picture"]):
            confidence = min(m.sound.score, m.action.score)
            z = min(peak_z[m.sound.event_id], peak_z[m.action.event_id])
            results.append({"start": m.sound.start, "end": m.sound.end, "confidence": float(confidence),
                            "strength": _strength(confidence, z, cfg), "sound": m.sound.to_dict(),
                            "action": m.action.to_dict(), "overlap": float(m.overlap)})
    else:
        kind = used[0]
        for e in events[kind]:
            as_dict = e.to_dict()
            results.append({"start": e.start, "end": e.end, "confidence": float(e.score),
                            "strength": _strength(e.score, peak_z[e.event_id], cfg),
                            "sound": as_dict if kind == "sound" else None,
                            "action": as_dict if kind == "picture" else None, "overlap": None})
    results.sort(key=lambda r: (-r["confidence"], r["start"]))
    results = results[:int(cfg.free_text["max_results"])]

    message = None
    if not results:
        results = _best_guesses(scores["sound" if query.kind == "both" else used[0]]["prob"], index,
                                float(cfg.free_text.get("guess_min", 0.0)))
        message = WEAK_MESSAGE if results else NO_MATCH

    timeline = {"duration": float(index.duration), "grid": [round(float(t), 4) for t in index.grid]}
    if "sound" in used:
        timeline["sound"] = _lane(query.sound_text, "sound", scores["sound"]["prob"], events["sound"], cfg)
    if "picture" in used:
        timeline["action"] = _lane(query.picture_text, "picture", scores["picture"]["prob"],
                                   events["picture"], cfg)
    return {"supported": True, "mode": "free", "kind": query.kind,
            "query": {"text": text, "sound": query.sound_text, "picture": query.picture_text},
            "results": results, "message": message, "timeline": timeline}
