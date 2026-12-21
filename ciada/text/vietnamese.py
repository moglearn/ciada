"""Vietnamese reader: one written syllable to sounds, by rule (northern pronunciation).

Vietnamese is written one syllable at a time, each with an opening consonant, a vowel group and
an optional closing consonant. Tones are dropped, except that the heavy tone (dot below) ends in
a glottal stop.
"""

from __future__ import annotations

import unicodedata

_OPEN = {
    "ngh": ["ŋ"], "ng": ["ŋ"], "nh": ["ɲ"], "gh": ["ɣ"], "gi": ["z"], "kh": ["x"], "ph": ["f"],
    "th": ["tʰ"], "tr": ["c"], "ch": ["c"], "qu": ["k", "w"],
    "b": ["b"], "c": ["k"], "d": ["z"], "đ": ["d"], "g": ["ɣ"], "h": ["h"], "k": ["k"],
    "l": ["l"], "m": ["m"], "n": ["n"], "p": ["p"], "q": ["k"], "r": ["z"], "s": ["s"],
    "t": ["t"], "v": ["v"], "x": ["s"],
}
_OPEN_LONGEST_FIRST = sorted(_OPEN, key=len, reverse=True)
_CLOSE = {"ch": "k", "nh": "ŋ", "ng": "ŋ", "c": "k", "m": "m", "n": "n", "p": "p", "t": "t"}
_CLOSE_LONGEST_FIRST = sorted(_CLOSE, key=len, reverse=True)

# vowel group -> sounds; a trailing glide letter is handled separately
_VOWELS = {
    "iê": ["i", "ə"], "ia": ["i", "ə"], "yê": ["i", "ə"], "ya": ["i", "ə"],
    "uô": ["u", "ə"], "ua": ["u", "ə"], "ươ": ["ɯ", "ə"], "ưa": ["ɯ", "ə"],
    "oa": ["w", "a"], "oă": ["w", "ă"], "oe": ["w", "ɛ"], "uê": ["w", "e"], "uy": ["w", "i"],
    "uâ": ["w", "ɤ̆"], "uơ": ["w", "ɤ"], "uyê": ["w", "i", "ə"], "uya": ["w", "i", "ə"],
    "a": ["a"], "ă": ["ă"], "â": ["ɤ̆"], "e": ["ɛ"], "ê": ["e"], "i": ["i"], "y": ["i"],
    "o": ["ɔ"], "ô": ["o"], "ơ": ["ɤ"], "u": ["u"], "ư": ["ɯ"], "oo": ["ɔ"], "ôô": ["o"],
}
_VOWEL_LETTERS = set("aăâeêioôơuưy")
_HEAVY_TONE = "\u0323"
_TONES = {"\u0300", "\u0301", "\u0303", "\u0309", "\u0323"}


def _strip_tone(syllable: str) -> tuple[str, bool]:
    heavy = False
    out = []
    for ch in unicodedata.normalize("NFD", syllable):
        if ch in _TONES:
            heavy = heavy or ch == _HEAVY_TONE
        else:
            out.append(ch)
    return unicodedata.normalize("NFC", "".join(out)), heavy


def read_vietnamese(syllable: str) -> list[str] | None:
    """Sounds of one written Vietnamese syllable ("người", "quan", "được"), or None if it is not one."""
    s, heavy = _strip_tone(str(syllable).strip().lower())
    if not s or not all(c in _VOWEL_LETTERS or c in "bcdđghklmnpqrstvx" for c in s):
        return None
    out: list[str] = []
    rest = s
    for o in _OPEN_LONGEST_FIRST:
        if rest.startswith(o):
            if o == "gi" and (len(rest) == 2 or rest[2] not in _VOWEL_LETTERS):
                out, rest = ["z"], rest[1:]  # gì, gìn: the i is the vowel
            elif o == "qu" and len(rest) == 2:
                continue
            else:
                out, rest = list(_OPEN[o]), rest[len(o):]
            break
    close = ""
    for c in _CLOSE_LONGEST_FIRST:
        if rest.endswith(c) and len(rest) > len(c):
            close, rest = c, rest[: -len(c)]
            break
    if not rest or not all(c in _VOWEL_LETTERS for c in rest):
        return None
    glide = ""
    if rest not in _VOWELS and len(rest) > 1 and rest[-1] in "iyou" and rest[:-1] in _VOWELS:
        glide, rest = rest[-1], rest[:-1]
    if rest not in _VOWELS:
        return None
    vowel = list(_VOWELS[rest])
    if close:  # the two-letter spellings stand for the full pair only in an open syllable
        if rest in ("ua",):
            vowel = ["w", "a"]
    if glide in ("y",) and vowel[-1] == "a":
        vowel[-1] = "ă"  # ay
    elif glide == "u" and vowel[-1] == "a":
        vowel[-1] = "ă"  # au
    if close in ("nh", "ch") and vowel[-1] == "a":
        vowel[-1] = "ɛ"  # anh, ach
    out += vowel
    if glide:
        out.append("j" if glide in "iy" else "w")
    if close:
        sound = _CLOSE[close]
        if close in ("ng", "c") and vowel[-1] in ("ɔ", "o", "u") and len(_VOWELS[rest]) == 1:
            sound = "ŋ͡m" if close == "ng" else "k͡p"  # lips close after a rounded vowel
        out.append(sound)
    if heavy and (not close or close in ("m", "n", "ng", "nh")):
        out.append("ʔ")
    return out
