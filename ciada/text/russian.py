"""Russian reader: a written word to sounds, by rule.

Russian letters give the consonants reliably: soft before е ё и ю я ь, voiceless at the end of
a word, and matching the voicing of the consonant that follows. What the spelling does not show
is which syllable is stressed, and unstressed vowels are reduced. Stress is known only
from a written mark, from ё, or in a word with one vowel; elsewhere vowels are read as unstressed.
"""

from __future__ import annotations

import unicodedata

_HARD = {
    "б": "b", "в": "v", "г": "ɡ", "д": "d", "ж": "ʐ", "з": "z", "к": "k", "л": "ɫ", "м": "m",
    "н": "n", "п": "p", "р": "r", "с": "s", "т": "t", "ф": "f", "х": "x", "ц": "t͡s", "ч": "t͡ɕ",
    "ш": "ʂ", "щ": "ɕ", "й": "j",
}
_SOFT = {
    "b": "bʲ", "v": "vʲ", "ɡ": "ɡʲ", "d": "dʲ", "z": "zʲ", "k": "kʲ", "ɫ": "lʲ", "m": "mʲ", "n": "nʲ",
    "p": "pʲ", "r": "rʲ", "s": "sʲ", "t": "tʲ", "f": "fʲ", "x": "xʲ",
}
_SOFTENING = set("еёиюяь")
_ALWAYS_HARD = set("жшц")
_VOWELS = set("аеёиоуыэюя")
_DEVOICE = {"b": "p", "v": "f", "ɡ": "k", "d": "t", "z": "s", "ʐ": "ʂ", "bʲ": "pʲ", "vʲ": "fʲ", "dʲ": "tʲ", "zʲ": "sʲ", "ɡʲ": "kʲ"}
_VOICE = {v: k for k, v in _DEVOICE.items()}
_VOICELESS = set(_VOICE) | {"x", "t͡s", "t͡ɕ", "ɕ", "xʲ"}
_VOICED_OBSTRUENT = set(_DEVOICE) - {"v", "vʲ"}  # в does not voice what comes before it
# vowel letter -> (stressed, unstressed), after a hard consonant or at the start
_PLAIN = {"а": ("a", "ə"), "о": ("o", "ə"), "у": ("u", "ʊ"), "ы": ("ɨ", "ɨ"), "э": ("ɛ", "ɛ")}
_IOTATED = {"е": ("e", "ɪ"), "ё": ("o", "o"), "ю": ("u", "ʊ"), "я": ("a", "ɪ"), "и": ("i", "ɪ")}
_ACUTE = "\u0301"
# letter groups said differently from how they are written
_RESPELL = (
    ("ться", "ца"), ("тся", "ца"), ("стн", "сн"), ("здн", "зн"), ("вств", "ств"), ("сч", "щ"), ("зч", "щ"),
    ("сш", "ш"), ("гк", "хк"), ("гч", "хч"), ("солнц", "сонц"), ("сердц", "серц"), ("конечно", "конешно"), ("скучн", "скушн"), ("сегодня", "севодня"), ("проект", "проэкт"), ("зж", "ж"), ("тст", "цт"), ("дст", "цт"), ("тск", "цк"), ("дск", "цк"), ("тц", "ц"), ("дц", "ц"),
)
_OGO_KEPT = {"много", "немного", "строго", "дорого", "долго"}
_SOFT_DENTAL = {"tʲ", "dʲ", "nʲ", "sʲ", "zʲ", "lʲ"}


def _stress(vowels: list[tuple[int, str]], marked: int | None) -> int | None:
    """Index in the word of the stressed vowel, or None when the spelling does not show it."""
    if marked is not None:
        return marked
    for pos, letter in vowels:
        if letter == "ё":
            return pos
    if len(vowels) == 1:
        return vowels[0][0]
    return None


def _letters(word: str) -> tuple[str, int | None]:
    raw = unicodedata.normalize("NFD", str(word).strip().lower()).replace("\u0438\u0306", "й").replace("\u0435\u0308", "ё")
    w = ""
    marked: int | None = None
    for ch in raw:
        if ch == _ACUTE:
            marked = len(w) - 1
        elif ch in "-'’":
            continue
        elif ch in _HARD or ch in _VOWELS or ch in "ьъ":
            w += ch
        else:
            return "", None
    return w, marked


def read_russian(word: str, *, reduce: bool = True, stress: int | None = None) -> list[str] | None:
    """Sounds of one Russian word, or None if it holds anything but Russian letters.

    A stress mark (combining acute) is used if the text has one; `stress` names the stressed
    vowel by its count from the start (0 for the first). With `reduce=False` every vowel is
    read in full, as if stressed.
    """
    w, marked = _letters(word)
    if not w:
        return None
    if stress is not None:
        positions = [k for k, ch in enumerate(w) if ch in _VOWELS]
        marked = positions[min(stress, len(positions) - 1)] if positions else None
    if w == "что":
        w = "што"
    if w.startswith("что") or w == "ничто":
        w = w.replace("что", "што", 1)
    for old, new in _RESPELL:  # each keeps the number of vowels, so a counted stress stays right
        while old in w:
            k = w.index(old)
            if marked is not None and marked > k:
                marked -= len(old) - len(new)
            w = w[:k] + new + w[k + len(old):]
    if w == "его" or (w.endswith(("ого", "его")) and len(w) > 3 and w not in _OGO_KEPT):
        w = w[:-2] + "во"
    n = len(w)
    stressed = _stress([(k, ch) for k, ch in enumerate(w) if ch in _VOWELS], marked)
    at = lambda k: w[k] if 0 <= k < n else ""
    out: list[str] = []
    is_cons: list[bool] = []
    for i, c in enumerate(w):
        prev, nxt = at(i - 1), at(i + 1)
        if c in "ьъ":
            continue
        if c in _HARD:
            if nxt == c and c != "й":
                continue  # doubled letter, said once
            sound = _HARD[c]
            if nxt in _SOFTENING and c not in _ALWAYS_HARD and sound in _SOFT:
                sound = _SOFT[sound]
            out.append(sound); is_cons.append(True)
            continue
        full = stressed == i or not reduce
        which = 0 if full else 1
        iotated = c in "еёюя" and (i == 0 or prev in _VOWELS or prev in "ьъ")
        if iotated:
            out.append("j"); is_cons.append(True)
        if c in _PLAIN:
            v = _PLAIN[c][which]
            if c in "ао" and not full and (i == 0 or stressed is not None and _next_vowel(w, i) == stressed):
                v = "ɐ"  # first sound of the word, or the syllable just before the stress
        else:
            v = _IOTATED[c][which]
            if prev in _ALWAYS_HARD:
                v = {"i": "ɨ", "ɪ": "ɨ", "e": "ɛ"}.get(v, v)
            if c == "е" and not full and i == n - 1:
                v = "e"
            if c == "я" and not full and i == n - 1:
                v = "ə"
        out.append(v); is_cons.append(False)
    # soft с, з before a soft dental
    for k in range(len(out) - 2, -1, -1):
        if out[k] in ("s", "z", "n") and out[k + 1] in _SOFT_DENTAL:
            out[k] = _SOFT[out[k]]
        elif out[k] == "d" and out[k + 1] == "nʲ":
            out[k] = "dʲ"
        elif out[k] == "n" and out[k + 1] in ("ɕ", "t͡ɕ"):
            out[k] = "nʲ"
    # voicing: voiceless at the end of the word, and matching the next obstruent
    for k in range(len(out) - 1, -1, -1):
        if not is_cons[k]:
            continue
        following = out[k + 1] if k + 1 < len(out) else None
        if following is None and len(out) == 1:
            continue  # a one-letter word (в, к, с) leans on the next word
        if following is None or following in _VOICELESS:
            out[k] = _DEVOICE.get(out[k], out[k])
        elif following in _VOICED_OBSTRUENT:
            out[k] = _VOICE.get(out[k], out[k])
    return out or None


def _next_vowel(w: str, i: int) -> int | None:
    for k in range(i + 1, len(w)):
        if w[k] in _VOWELS:
            return k
    return None
