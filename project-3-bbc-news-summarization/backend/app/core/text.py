"""Sentence splitting and tokenisation (pure regex, no external data downloads)."""
from __future__ import annotations

import re

_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc", "ltd", "co", "corp",
    "no", "gen", "col", "lt", "sen", "rep", "gov", "approx", "dept", "est", "fig", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "mt", "ave", "u.s",
    "u.k", "e.g", "i.e", "cf",
}
_BOUNDARY = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'”’)]))\s+(?=[\"“‘(\[]?[A-Z0-9])")
_TOKEN = re.compile(r"[a-z0-9]+")


def _is_abbrev(piece: str) -> bool:
    last = piece.rstrip().split(" ")[-1].lower().rstrip(".")
    if last in _ABBREV:
        return True
    return len(last) == 1 and last.isalpha() and piece.rstrip().endswith(".")  # initials "J."


def split_sentences_with_paragraphs(text: str) -> list[tuple[str, int]]:
    """Split text into (sentence, paragraph_index). Newlines delimit paragraphs."""
    out: list[tuple[str, int]] = []
    para = -1
    for line in re.split(r"\r?\n", text or ""):
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        para += 1
        merged: list[str] = []
        for piece in _BOUNDARY.split(line):
            if merged and _is_abbrev(merged[-1]):
                merged[-1] = merged[-1] + " " + piece
            else:
                merged.append(piece)
        for s in merged:
            s = s.strip()
            if any(ch.isalnum() for ch in s):
                out.append((s, para))
    return out


def split_sentences(text: str) -> list[str]:
    return [s for s, _ in split_sentences_with_paragraphs(text)]


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def extract_title(text: str) -> tuple[str | None, str]:
    """Detect a headline: a short first line without terminal punctuation followed by more text."""
    lines = [ln.strip() for ln in re.split(r"\r?\n", text or "") if ln.strip()]
    if len(lines) >= 2 and len(lines[0]) <= 150 and not lines[0].endswith((".", "!", "?", '"', "”")):
        return lines[0], "\n".join(lines[1:])
    return None, text
