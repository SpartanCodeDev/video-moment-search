"""Bounded query parser (PLAN §5): one sound + one action joined by 'while' or 'when'.

No fuzzy matching on purpose: each part must exactly equal a known alias, so the
system never silently guesses what the user meant.
"""

from __future__ import annotations

import re

from vms.config import AppConfig
from vms.types import ParsedQuery

UNSUPPORTED_MESSAGE = ("Sorry, I can only search for one sound and one visible action "
                       "joined by 'while' or 'when'.")
COMMANDS = ["find me", "find", "show me", "show", "search for", "search",
            "where is", "where's", "locate", "play"]
ARTICLES = ("the", "a", "an")


def clean_text(text: str) -> str:
    """Lower-case, keep only a-z 0-9 ' and spaces, collapse spaces."""
    text = re.sub(r"[^a-z0-9' ]", " ", text.lower())
    return " ".join(text.split())


def _strip_command(text: str) -> str:
    """Remove one leading command phrase, trying the longest phrases first."""
    for cmd in sorted(COMMANDS, key=len, reverse=True):
        if text == cmd:
            return ""
        if text.startswith(cmd + " "):
            return text[len(cmd) + 1:]
    return text


def _strip_article(words: list[str]) -> list[str]:
    return words[1:] if words and words[0] in ARTICLES else words


def _clean_sound_part(words: list[str]) -> str:
    """'the sound of a gunshot' -> 'gunshot'; 'the gunshot sound' -> 'gunshot'."""
    words = _strip_article(words)
    if words[:2] in (["sound", "of"], ["noise", "of"]):
        words = _strip_article(words[2:])
    if words and words[-1] in ("sound", "sounds", "noise"):
        words = words[:-1]
    return " ".join(words)


def _find_label(phrase: str, kind: str, cfg: AppConfig) -> str | None:
    """The class of the given kind that has `phrase` as an alias, if any."""
    for c in cfg.classes.values():
        if c.kind == kind and phrase in c.aliases:
            return c.label
    return None


def parse_query(text: str, cfg: AppConfig) -> ParsedQuery:
    """Parse a query like 'Find the gunshot sound while the door closes'."""
    unsupported = ParsedQuery(supported=False, text=text, message=UNSUPPORTED_MESSAGE,
                              example=cfg.example_query)
    words = _strip_command(clean_text(text or "")).split()
    positions = [i for i, w in enumerate(words) if w in cfg.connectors]
    if len(positions) != 1:
        return unsupported
    cut = positions[0]
    sound = _find_label(_clean_sound_part(words[:cut]), "sound", cfg)
    action = _find_label(" ".join(_strip_article(words[cut + 1:])), "action", cfg)
    if sound is None or action is None:
        return unsupported
    return ParsedQuery(supported=True, text=text, sound_label=sound, action_label=action,
                       connector=words[cut])
