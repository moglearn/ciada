"""Punctuation in text that is written without spaces: it stays with the word it is written against, as "word," does elsewhere."""

from __future__ import annotations

import re
import unicodedata

_kind = lambda c: unicodedata.category(c)


def half_width(text: str) -> str:
    """Letters and digits in their ordinary width; punctuation as it was, but between digits (８：３０)."""
    text = re.sub(r"(?<=\d)：(?=\d)", ":", text)
    return "".join(c if _kind(c)[0] == "P" and c != "％" else unicodedata.normalize("NFKC", c) for c in unicodedata.normalize("NFC", text))


def with_marks(words: list[str], text: str) -> list[str]:
    """The words with the marks that stand against them in `text`, where they follow one another in this order."""
    out, at = [], 0
    for w in words:
        a = text.find(w, at)
        if a < 0:
            out.append(w)
            continue
        b = a + len(w)
        while a > at and _kind(text[a - 1]) in ("Ps", "Pi"):
            a -= 1
        while b < len(text) and _kind(text[b]) in ("Pe", "Pf", "Po") and text[b] not in "%&@#/\\・*":
            b += 1
        out.append(text[a:b])
        at = b
    return out
