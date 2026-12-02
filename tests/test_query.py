"""Tests for vms/query.py (PLAN §5)."""
import os

import pytest

from vms.config import load_config
from vms.query import UNSUPPORTED_MESSAGE, parse_query

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "config.yaml")


@pytest.fixture(scope="module")
def cfg():
    return load_config(CONFIG, None)


@pytest.mark.parametrize("text, sound, action, connector", [
    ("Find the gunshot sound while the door closes.", "gunshot", "door_closing", "while"),
    ("find the dog bark when the door is closing", "dog_bark", "door_closing", "when"),
    ("Show me a dog barking while the doors close", "dog_bark", "door_closing", "while"),
    ("Where's the bell when someone waves", "bell", "person_waving", "when"),
    ("the sound of a gunshot while the door shuts", "gunshot", "door_closing", "while"),
    ("Where is gunfire, when the door closes?!", "gunshot", "door_closing", "when"),
])
def test_supported(cfg, text, sound, action, connector):
    q = parse_query(text, cfg)
    assert q.supported
    assert (q.sound_label, q.action_label, q.connector, q.text) == (sound, action, connector, text)


@pytest.mark.parametrize("text", [
    "",
    "find the gunshot",
    "gunshot while door closes when bell",
    "find the door closes while the gunshot",
    "find the cat meow while the door closes",
    "find the gunshot while the window opens",
    "find the gunshots sound sound while the door closes",
])
def test_unsupported(cfg, text):
    q = parse_query(text, cfg)
    assert not q.supported
    assert q.message == UNSUPPORTED_MESSAGE
    assert q.example == cfg.example_query
    assert q.sound_label is None and q.action_label is None


def test_generated_t01_phrasings_parse(cfg):
    """The phrasings used by data_prep.generate_queries must all be understood."""
    from vms import data_prep
    for n in range(24):
        for sound in data_prep.SOUND_PHRASES:
            for action in data_prep.ACTION_PHRASES:
                q = parse_query(data_prep._query_text(n, sound, action), cfg)
                assert (q.supported, q.sound_label, q.action_label) == (True, sound, action)
