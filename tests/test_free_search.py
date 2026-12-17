"""Tests for free-text search (T21): parser, scores, events, server router. No models: fake encoders."""
import json
import os
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_api import FakeIndexer, fake_probe, make_client, upload, wait_ready  # noqa: F401 (fixture)
from vms.config import load_config, with_overrides
from vms.events import grid_times
from vms.free_search import (FreeQuery, free_scores, free_search, parse_free_query)
from vms.search import search
from vms.types import Event, VideoIndex

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "config.yaml")
DIM = 64
SCALE = 20.0


def vec(name: str) -> np.ndarray:
    """A fixed pseudo-random unit vector per name (different names are almost orthogonal)."""
    v = np.random.default_rng(zlib.crc32(name.encode())).normal(size=DIM)
    return (v / np.linalg.norm(v)).astype(np.float32)


class FakeEncoder:
    """embed_text maps texts to fixed vectors: `same` lists texts that all share the vector of `key`."""

    def __init__(self, same=None, scale=SCALE):
        self.same = same or {}                 # text -> name of the vector it should have
        self.logit_scale = scale
        self.seen = []

    def embed_text(self, texts):
        self.seen.append(list(texts))
        return np.stack([vec(self.same.get(t, t)) for t in texts])


def encoders(query_name="JET", sound_same=None, picture_same=None):
    """Both prompts of the sound query map to vec('JET'); both prompts of the picture query to vec('PLANE')."""
    same = {"the sound of fighter jet engine": "JET", "fighter jet engine": "JET",
            "plane taking off": "PLANE", "a video of plane taking off": "PLANE",
            "the sound of gunshot": "GUN", "gunshot": "GUN",
            "the sound of dog barking": "DOG", "dog barking": "DOG"}
    return SimpleNamespace(clap=FakeEncoder({**same, **(sound_same or {})}),
                           xclip=FakeEncoder({**same, **(picture_same or {})}))


_CFG = load_config(CONFIG, None)
SOUND_BG = _CFG.free_text["sound_background"]       # "noise" windows are exactly the background prompts:
PICTURE_BG = _CFG.free_text["picture_background"]   # clearly "not the query" for the softmax


def make_index(duration=10.0, sound_at=(), picture_at=(), sound_name="JET", picture_name="PLANE",
               audio_db=None):
    """Windows listed in sound_at / picture_at (seconds) equal the query vector; the others are 'noise'."""
    grid = grid_times(duration, 0.25)
    k = len(grid)
    audio = np.stack([vec(sound_name) if any(abs(t - a) < 1e-6 for a in sound_at) else vec(SOUND_BG[i % len(SOUND_BG)])
                      for i, t in enumerate(grid)])
    video = np.stack([vec(picture_name) if any(abs(t - a) < 1e-6 for a in picture_at) else vec(PICTURE_BG[i % len(PICTURE_BG)])
                      for i, t in enumerate(grid)])
    return VideoIndex(video_id="a" * 16, duration=duration, step=0.25, grid=grid.tolist(), raw_scores={},
                      audio_db=[0.0] * k if audio_db is None else list(audio_db),
                      audio_emb=audio.astype(np.float32), video_emb=video.astype(np.float32))


@pytest.fixture
def cfg():
    return load_config(CONFIG, None)


# ---------------------------------------------------------------- parse_free_query

@pytest.mark.parametrize("text, expected", [
    ("fighter jet engine", ("sound", "fighter jet engine", None)),
    ("Find me a dog barking!", ("sound", "dog barking", None)),
    ("show the sound of a jet engine", ("sound", "jet engine", None)),
    ("the sound of a jet engine", ("sound", "jet engine", None)),
    ("search for applause sounds", ("sound", "applause", None)),
    ("where's the engine noise", ("sound", "engine", None)),
    ("jump to a gunshot", ("sound", "gunshot", None)),
    ("play  APPLAUSE", ("sound", "applause", None)),
    ("locate the siren", ("sound", "siren", None)),
])
def test_parse_single(text, expected):
    q = parse_free_query(text)
    assert (q.kind, q.sound_text, q.picture_text) == expected


def test_parse_command_longest_first_and_only_one():
    assert parse_free_query("find me a cat").text == "a cat"        # "find me", not "find"
    assert parse_free_query("find find cat").text == "find cat"     # only ONE command is removed
    assert parse_free_query("show me the sound of a cat").sound_text == "cat"


@pytest.mark.parametrize("connector", ["while", "when", "during"])
def test_parse_both(connector):
    q = parse_free_query(f"Find the gunshot sound {connector} the door closes")
    assert q == FreeQuery(text=f"the gunshot sound {connector} the door closes", kind="both",
                          sound_text="gunshot", picture_text="door closes")


def test_parse_both_ignores_mode_hint():
    for hint in ("auto", "sound", "picture"):
        assert parse_free_query("a dog barking while a car passes", hint).kind == "both"


def test_parse_mode_hint():
    assert parse_free_query("a plane taking off").kind == "sound"                  # auto -> sound
    assert parse_free_query("a plane taking off", "sound").kind == "sound"
    q = parse_free_query("a plane taking off", "picture")
    assert (q.kind, q.sound_text, q.picture_text) == ("picture", None, "plane taking off")
    assert parse_free_query("a plane taking off", "weird").kind == "sound"


def test_parse_two_connectors_is_one_part():
    q = parse_free_query("people talking while it rains during winter")
    assert q.kind == "sound" and q.sound_text == "people talking while it rains during winter"


def test_connector_must_be_a_whole_word():
    q = parse_free_query("the whiledoor sound")
    assert q.kind == "sound" and q.sound_text == "whiledoor"


@pytest.mark.parametrize("text", ["", "   ", None, "find", "show me", "!!!", "the", "find the sound of",
                                  "while the door closes", "a gunshot while", "the sound while the door closes"])
def test_parse_empty_is_none(text):
    assert parse_free_query(text) is None


# ---------------------------------------------------------------- free_scores

def test_free_scores_matching_window_stands_out(cfg):
    index = make_index(sound_at=[4.0])
    s = free_scores(index, "fighter jet engine", "sound", encoders().clap, cfg)
    k = index.grid.index(4.0)
    assert s["prob"][k] > 0.5 and s["z"][k] > 2.0 and s["cos"][k] == pytest.approx(1.0, abs=1e-5)
    others = np.delete(np.arange(len(index.grid)), k)
    assert s["prob"][others].max() < 0.5
    assert s["top1"][k] and not s["top1"][others].any()   # only the matching window beats every vocabulary word
    assert len(s["prob"]) == len(s["z"]) == len(s["cos"]) == len(index.grid)


def test_free_scores_prompts_and_picture_kind(cfg):
    index = make_index(picture_at=[2.0])
    enc = encoders()
    s = free_scores(index, "plane taking off", "picture", enc.xclip, cfg)
    assert enc.xclip.seen[0] == ["plane taking off", "a video of plane taking off"]
    assert enc.xclip.seen[1] == list(cfg.free_text["picture_background"])
    k = index.grid.index(2.0)
    assert s["prob"][k] > 0.5 and s["z"][k] > 2.0
    enc2 = encoders()
    free_scores(index, "fighter jet engine", "sound", enc2.clap, cfg)
    assert enc2.clap.seen[0] == ["the sound of fighter jet engine", "fighter jet engine"]


def test_background_too_close_to_the_query_is_dropped(cfg):
    index = make_index(sound_at=[4.0])
    k = index.grid.index(4.0)
    # "music" gets the same vector as the query: kept, it would eat half of the probability.
    close = encoders(sound_same={"music": "JET"})
    p_dropped = free_scores(index, "fighter jet engine", "sound", close.clap, cfg)["prob"][k]
    assert p_dropped > 0.9
    # With the check disabled (all backgrounds far away) the number is the same -> the close one was ignored.
    far = encoders()
    assert free_scores(index, "fighter jet engine", "sound", far.clap, cfg)["prob"][k] == pytest.approx(p_dropped, abs=1e-3)
    # A background that is NOT too close (cos 0.8) is kept and does lower the probability a little.
    mix = vec("JET") * 0.8 + vec("other") * 0.6
    enc = encoders()
    enc.clap.embed_text_orig = enc.clap.embed_text
    enc.clap.embed_text = lambda texts: np.stack([mix / np.linalg.norm(mix) if t == "music" else enc.clap.embed_text_orig([t])[0]
                                                   for t in texts])
    p_kept = free_scores(index, "fighter jet engine", "sound", enc.clap, cfg)["prob"][k]
    assert p_kept < p_dropped


def test_all_backgrounds_dropped_still_works(cfg):
    cfg2 = with_overrides(cfg, free_text={**cfg.free_text, "sound_background": []})
    index = make_index(sound_at=[4.0])
    s = free_scores(index, "fighter jet engine", "sound", encoders().clap, cfg2)
    assert np.allclose(s["prob"], 1.0)


def test_silence_gate(cfg):
    index = make_index(sound_at=[4.0])
    k = index.grid.index(4.0)
    index.audio_db[k] = cfg.silence_floor_db - 10          # the matching window is silent
    s = free_scores(index, "fighter jet engine", "sound", encoders().clap, cfg)
    assert s["prob"][k] == 0.0 and s["z"][k] == 0.0
    # gated-in windows are not affected by it
    assert s["prob"][k + 1] == pytest.approx(
        free_scores(make_index(sound_at=[4.0]), "fighter jet engine", "sound", encoders().clap, cfg)["prob"][k + 1])
    # pictures are never gated
    index2 = make_index(picture_at=[4.0], audio_db=[-100.0] * len(index.grid))
    p = free_scores(index2, "plane taking off", "picture", encoders().xclip, cfg)
    assert p["prob"][index2.grid.index(4.0)] > 0.5


def test_all_silent_gives_zero(cfg):
    index = make_index(sound_at=[4.0], audio_db=[-100.0] * 41)
    s = free_scores(index, "fighter jet engine", "sound", encoders().clap, cfg)
    assert not s["prob"].any() and not s["z"].any()


def test_free_scores_bad_inputs(cfg):
    with pytest.raises(ValueError, match="older version"):
        free_scores(VideoIndex(video_id="x", duration=1.0, step=0.25, grid=[0.0], raw_scores={}), "a", "sound",
                    encoders().clap, cfg)
    with pytest.raises(ValueError):
        free_scores(make_index(), "a", "taste", encoders().clap, cfg)


# ---------------------------------------------------------------- free_search

def test_search_sound(cfg):
    index = make_index(sound_at=[3.0, 3.25, 3.5, 7.0])
    r = free_search(index, "Find the fighter jet engine", cfg, encoders())
    assert (r["supported"], r["mode"], r["kind"], r["message"]) == (True, "free", "sound", None)
    assert r["query"] == {"text": "Find the fighter jet engine", "sound": "fighter jet engine", "picture": None}
    assert len(r["results"]) == 2
    long, short = r["results"]                            # sorted by score, ties -> earlier
    assert (long["start"], long["end"]) == (2.875, 3.625) and (short["start"], short["end"]) == (6.875, 7.125)
    for res in r["results"]:
        assert res["strength"] == "strong" and res["confidence"] > 0.9 and res["action"] is None and res["overlap"] is None
        assert res["sound"]["label"] == "fighter jet engine" and res["sound"]["start"] == res["start"]
    lane = r["timeline"]["sound"]
    assert (lane["label"], lane["display"], lane["kind"], lane["threshold"]) == ("fighter jet engine", "fighter jet engine", "sound", 0.3)
    assert len(lane["scores"]) == len(r["timeline"]["grid"]) == 41 and len(lane["events"]) == 2
    assert "action" not in r["timeline"] and r["timeline"]["duration"] == 10.0
    assert max(lane["scores"]) == lane["scores"][12] and lane["scores"][12] == round(lane["scores"][12], 4)


def test_events_are_clipped_to_the_video(cfg):
    index = make_index(sound_at=[0.0, 10.0])
    r = free_search(index, "fighter jet engine", cfg, encoders())
    assert sorted((x["start"], x["end"]) for x in r["results"]) == [(0.0, 0.125), (9.875, 10.0)]


def test_search_picture(cfg):
    index = make_index(picture_at=[5.0, 5.25])
    r = free_search(index, "a plane taking off", cfg, encoders(), "picture")
    assert r["kind"] == "picture" and r["query"]["sound"] is None and r["query"]["picture"] == "plane taking off"
    res, = r["results"]
    assert (res["start"], res["end"]) == (4.875, 5.375) and res["sound"] is None and res["action"]["label"] == "plane taking off"
    assert "sound" not in r["timeline"]
    assert r["timeline"]["action"]["kind"] == "picture" and r["timeline"]["action"]["label"] == "plane taking off"


def test_search_both_requires_overlap(cfg):
    enc = encoders()
    # sound at 2.0 s, picture at 2.0 s too -> overlap; a second sound at 8.0 s has no picture -> dropped
    index = make_index(sound_at=[2.0, 8.0], picture_at=[1.75, 2.0, 2.25])
    r = free_search(index, "fighter jet engine while a plane taking off", cfg, enc)
    assert r["kind"] == "both" and r["message"] is None
    assert r["query"]["sound"] == "fighter jet engine" and r["query"]["picture"] == "plane taking off"
    res, = r["results"]
    assert (res["start"], res["end"]) == (1.875, 2.125) == (res["sound"]["start"], res["sound"]["end"])
    assert (res["action"]["start"], res["action"]["end"]) == (1.625, 2.375)
    assert res["overlap"] == pytest.approx(0.25)
    assert res["confidence"] == min(res["sound"]["score"], res["action"]["score"])
    assert res["strength"] == "strong"
    assert set(r["timeline"]) == {"duration", "grid", "sound", "action"}
    assert r["timeline"]["sound"]["kind"] == "sound" and r["timeline"]["action"]["kind"] == "picture"


def test_search_both_touching_does_not_overlap(cfg):
    # sound event 2.875-3.125, picture event 3.125-3.375: they only touch
    index = make_index(sound_at=[3.0], picture_at=[3.25])
    r = free_search(index, "fighter jet engine during a plane taking off", cfg, encoders())
    assert all(x["strength"] == "weak" for x in r["results"])


def test_search_both_wrong_time_gives_weak_guesses(cfg):
    index = make_index(sound_at=[2.0], picture_at=[8.0])
    r = free_search(index, "fighter jet engine when a plane taking off", cfg, encoders())
    assert r["message"] == "No clear match — these are the closest moments."
    top = r["results"][0]
    assert top["strength"] == "weak" and (top["start"], top["end"]) == (1.5, 2.5)     # around the best SOUND moment
    assert top["sound"] is None and top["action"] is None and top["overlap"] is None


def test_weak_guesses(cfg):
    index = make_index(sound_at=[])                        # nothing matches
    cfg2 = with_overrides(cfg, free_text={**cfg.free_text, "p_min": 0.99999, "guess_min": 0.0})
    r = free_search(index, "fighter jet engine", cfg2, encoders())
    assert r["message"] == "No clear match — these are the closest moments."
    guesses = r["results"]
    assert 1 <= len(guesses) <= 3 and all(g["strength"] == "weak" for g in guesses)
    confs = [g["confidence"] for g in guesses]
    assert confs == sorted(confs, reverse=True)
    mids = [(g["start"] + g["end"]) / 2 for g in guesses]
    assert all(abs(a - b) >= 2.0 - 1e-9 for i, a in enumerate(mids) for b in mids[i + 1:])
    for g in guesses:
        assert g["end"] - g["start"] <= 1.0 + 1e-9 and 0.0 <= g["start"] < g["end"] <= 10.0
        assert 0.0 < g["confidence"] < 0.99999


def test_weak_guess_is_around_the_best_window(cfg):
    index = make_index(sound_at=[5.0])
    cfg2 = with_overrides(cfg, free_text={**cfg.free_text, "z_min": 1e9})      # nothing passes the z test
    r = free_search(index, "fighter jet engine", cfg2, encoders())
    assert r["message"] is not None
    assert (r["results"][0]["start"], r["results"][0]["end"]) == (4.5, 5.5)
    assert r["results"][0]["confidence"] > 0.9


def test_silent_video_has_no_guesses(cfg):
    index = make_index(sound_at=[4.0], audio_db=[-100.0] * 41)
    r = free_search(index, "fighter jet engine", cfg, encoders())
    assert r["results"] == [] and r["message"] == "No match found."


def test_max_results(cfg):
    index = make_index(duration=40.0, sound_at=[float(t) for t in range(1, 30, 2)])   # 2 s apart: never joined
    cfg2 = with_overrides(cfg, free_text={**cfg.free_text, "max_results": 3})
    assert len(free_search(index, "fighter jet engine", cfg2, encoders())["results"]) == 3
    assert len(free_search(index, "fighter jet engine", cfg, encoders())["results"]) == 10


def test_strength_likely_when_not_strong(cfg):
    index = make_index(sound_at=[4.0])
    cfg2 = with_overrides(cfg, free_text={**cfg.free_text, "strong_p": 1.1})
    r = free_search(index, "fighter jet engine", cfg2, encoders())
    assert r["results"][0]["strength"] == "likely"


def test_old_index_raises(cfg):
    index = make_index(sound_at=[4.0])
    index.audio_emb = index.video_emb = None
    for q in ("fighter jet engine", "a plane taking off while a dog barking"):
        with pytest.raises(ValueError, match="analysed with an older version; please analyse it again"):
            free_search(index, q, cfg, encoders())
    only_audio = make_index(sound_at=[4.0])
    only_audio.video_emb = None
    free_search(only_audio, "fighter jet engine", cfg, encoders())                  # sound only: fine
    with pytest.raises(ValueError):
        free_search(only_audio, "fighter jet engine", cfg, encoders(), "picture")   # picture needs video_emb
    with pytest.raises(ValueError):
        free_search(make_index(), "   ", cfg, encoders())


def test_response_is_json_serializable(cfg):
    for q, mode in [("fighter jet engine", "auto"), ("a plane taking off", "picture"),
                    ("fighter jet engine while a plane taking off", "auto"), ("nothing here", "auto")]:
        r = free_search(make_index(sound_at=[2.0, 5.0], picture_at=[2.0, 5.0]), q, cfg, encoders(), mode)
        assert json.loads(json.dumps(r)) == r


# ---------------------------------------------------------------- server router

QUERY = "Find the dog bark while the door closes"          # fits the fixed vocabulary


class FreeIndexer(FakeIndexer):
    """Like FakeIndexer (bark + door closings as supplied events) but with embeddings and text encoders."""

    def __init__(self, with_embeddings=True, **kw):
        super().__init__(**kw)
        self.with_embeddings = with_embeddings
        self.encoder_calls = 0

    def text_encoders(self):
        self.encoder_calls += 1
        return encoders()

    def index_video(self, path, video_id=None, progress=None, use_cache=True):
        index = super().index_video(path, video_id, progress, use_cache)
        if self.with_embeddings:
            full = make_index(duration=30.0, sound_at=[24.25], picture_at=[10.0, 10.25])
            index.audio_emb, index.video_emb = full.audio_emb, full.video_emb
        return index


def _ready(cfg, tmp_path, indexer=None, **kw):
    client, app, indexer = make_client(cfg, tmp_path, indexer or FreeIndexer(), **kw)
    vid = upload(client).json()["video_id"]
    wait_ready(app, vid)
    return client, vid, indexer


def _post(client, vid, query, **body):
    return client.post(f"/api/videos/{vid}/search", json={"query": query, **body})


def test_calibrated_query_same_as_before_plus_mode(cfg, tmp_path):
    client, vid, indexer = _ready(cfg, tmp_path)            # calibrated_only is off in make_client
    res = _post(client, vid, QUERY).json()
    assert res.pop("mode") == "calibrated"
    assert res == search(indexer.cache[vid], QUERY, cfg, "overlap") and len(res["results"]) == 1
    assert indexer.encoder_calls == 0


def test_calibrated_query_with_calibration_guard_on(tmp_path):
    cal = os.path.join(os.path.dirname(CONFIG), "calibration.json")
    if not os.path.exists(cal):
        pytest.skip("configs/calibration.json not committed")
    cfg = load_config(CONFIG, cal)
    client, vid, indexer = _ready(cfg, tmp_path, calibrated_only=True)
    res = _post(client, vid, QUERY, method="overlap").json()
    assert res["mode"] == "calibrated" and res["method"] == "overlap" and indexer.encoder_calls == 0
    assert {k: v for k, v in res.items() if k != "mode"} == search(indexer.cache[vid], QUERY, cfg, "overlap")
    # an uncalibrated class is no longer refused: it becomes a free-text search
    res = _post(client, vid, "Find the gunshot while someone waves").json()
    assert res["mode"] == "free" and res["kind"] == "both" and indexer.encoder_calls == 1


def test_free_query_is_a_free_search(cfg, tmp_path):
    client, vid, indexer = _ready(cfg, tmp_path)
    res = _post(client, vid, "fighter jet engine").json()
    assert res["mode"] == "free" and res["kind"] == "sound" and res["supported"] is True
    assert [(r["start"], r["end"]) for r in res["results"]] == [(24.125, 24.375)]
    assert indexer.encoder_calls == 1
    res = _post(client, vid, "a plane taking off", mode="picture").json()
    assert res["kind"] == "picture" and [(r["start"], r["end"]) for r in res["results"]] == [(9.875, 10.375)]
    res = _post(client, vid, "fighter jet engine while a plane taking off").json()
    assert res["kind"] == "both" and res["results"][0]["strength"] == "weak"       # 24 s sound, 10 s picture


def test_door_opens_is_now_free_text(cfg, tmp_path):
    client, vid, _ = _ready(cfg, tmp_path)
    res = _post(client, vid, "Find the gunshot sound when the door opens").json()
    assert res["supported"] is True and res["mode"] == "free" and res["kind"] == "both"
    assert res["query"]["picture"] == "door opens"


def test_free_query_without_embeddings_is_409(cfg, tmp_path):
    client, vid, indexer = _ready(cfg, tmp_path, FreeIndexer(with_embeddings=False))
    r = _post(client, vid, "fighter jet engine")
    assert r.status_code == 409
    assert r.json() == {"error": "This video was analysed with an older version; please analyse it again."}
    assert indexer.encoder_calls == 0
    # the fixed-vocabulary search does not need embeddings
    assert _post(client, vid, QUERY).json()["mode"] == "calibrated"


def test_value_error_from_free_search_is_409(cfg, tmp_path, monkeypatch):
    from app import server as server_mod
    client, vid, _ = _ready(cfg, tmp_path)

    def boom(*a, **k):
        raise ValueError("something specific")
    monkeypatch.setattr(server_mod, "free_search", boom)
    r = _post(client, vid, "fighter jet engine")
    assert r.status_code == 409 and r.json() == {"error": "something specific"}


@pytest.mark.parametrize("query", ["", "   ", "find", "show me the", "while"])
def test_nothing_to_search_for_is_unsupported(cfg, tmp_path, query):
    client, vid, _ = _ready(cfg, tmp_path)
    res = _post(client, vid, query).json()
    assert res["supported"] is False
    assert res["message"] == "Type what you are looking for, e.g. 'fighter jet engine' or 'gunshot while the door closes'."
    assert res["example"] == cfg.example_query and set(res["vocabulary"]) == {"sounds", "actions"}


def test_bad_mode_is_422(cfg, tmp_path):
    client, vid, _ = _ready(cfg, tmp_path)
    r = _post(client, vid, "fighter jet engine", mode="smell")
    assert r.status_code == 422 and "error" in r.json()


def test_moments_less_than_merge_gap_apart_are_joined(cfg):
    index = make_index(sound_at=[4.0, 4.75])           # two matching windows 0.75 s apart (2 bins in between)
    joined = free_search(index, "fighter jet engine", cfg, encoders(), "sound")["results"]
    assert [(r["start"], r["end"]) for r in joined] == [(3.875, 4.875)]
    cfg2 = with_overrides(cfg, free_text={**cfg.free_text, "merge_gap_s": 0.0})
    apart = free_search(index, "fighter jet engine", cfg2, encoders(), "sound")["results"]
    assert len(apart) == 2


def test_no_closest_moments_below_guess_min(cfg):
    index = make_index(sound_at=[])                    # nothing matches: only noise windows
    out = free_search(index, "fighter jet engine", with_overrides(cfg, free_text={**cfg.free_text, "guess_min": 0.99}),
                      encoders(), "sound")
    assert out["results"] == [] and out["message"] == "No match found."
