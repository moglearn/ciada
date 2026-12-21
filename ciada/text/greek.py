"""Greek reader: a written word to sounds, by rule.

Modern Greek spelling gives the sounds almost without exception. The written accent matters in
one place: an unstressed "i" sound between a consonant and a vowel is not a vowel but softens
the consonant before it (μάτια, δουλειά), while a stressed one stays a vowel (σημασία).
"""

from __future__ import annotations

import unicodedata

_VOWELS = {"α": "a", "ε": "e", "η": "i", "ι": "i", "ο": "o", "υ": "i", "ω": "o"}
_PAIRS = {"ου": "u", "αι": "e", "ει": "i", "οι": "i", "υι": "i"}
_V_PAIRS = {"αυ": "a", "ευ": "e", "ηυ": "i"}  # the υ is said v or f
_CONSONANTS = {
    "β": "v", "γ": "ɣ", "δ": "ð", "ζ": "z", "θ": "θ", "κ": "k", "λ": "l", "μ": "m", "ν": "n",
    "ξ": "k s", "π": "p", "ρ": "ɾ", "σ": "s", "τ": "t", "φ": "f", "χ": "x", "ψ": "p s",
}
_VOICED = set("βγδζλμνρ")
_FRONT = {"κ": "c", "γ": "ʝ", "χ": "ç"}  # before e and i
_ACUTE, _DIAERESIS = "\u0301", "\u0308"


def _letters(word: str) -> list[tuple[str, bool, bool]] | None:
    """(letter, has accent, has diaeresis) for each letter, or None if a character is not Greek."""
    out: list[tuple[str, bool, bool]] = []
    for ch in unicodedata.normalize("NFD", word.lower()):
        if ch in (_ACUTE, _DIAERESIS):
            if not out:
                return None
            letter, accent, split = out[-1]
            out[-1] = (letter, accent or ch == _ACUTE, split or ch == _DIAERESIS)
        elif ch == "ς":
            out.append(("σ", False, False))
        elif ch in _VOWELS or ch in _CONSONANTS:
            out.append((ch, False, False))
        elif ch in "'’-":
            continue
        else:
            return None
    return out


def _units(letters: list[tuple[str, bool, bool]]) -> list[tuple[str, str, bool, bool]]:
    """Group letters into units: ("V", sound, stressed, can soften) or ("C", letter, -, -)."""
    units: list[tuple[str, str, bool, bool]] = []
    i, n = 0, len(letters)
    while i < n:
        letter, accent, _ = letters[i]
        if letter in _CONSONANTS:
            units.append(("C", letter, False, False))
            i += 1
            continue
        pair = ""
        if i + 1 < n and not accent and not letters[i + 1][2]:  # άι and αϊ are two vowels
            pair = letter + letters[i + 1][0]
        if pair in _PAIRS:
            sound = _PAIRS[pair]
            units.append(("V", sound, letters[i + 1][1], sound == "i"))
            i += 2
        elif pair in _V_PAIRS:
            units.append(("V", _V_PAIRS[pair], letters[i + 1][1], False))
            units.append(("C", "υ", False, False))
            i += 2
        else:
            units.append(("V", _VOWELS[letter], accent, letter in "ιυ"))
            i += 1
    return units


def read_greek(word: str) -> list[str] | None:
    """Sounds of one Greek word ("καλημέρα", "δουλειά"), or None if it holds anything but Greek letters."""
    letters = _letters(str(word).strip())
    if not letters:
        return None
    units = _units(letters)
    n = len(units)
    kind = lambda k: units[k][0] if 0 <= k < n else ""
    value = lambda k: units[k][1] if 0 <= k < n else ""
    out: list[str] = []
    i = 0
    while i < n:
        what, x, _, _ = units[i]
        if what == "V":
            out.append(x)
            i += 1
            continue
        nxt = value(i + 1) if kind(i + 1) == "C" else ""
        if x == "υ":  # from αυ, ευ
            voiced_next = kind(i + 1) == "V" or nxt in _VOICED
            out.append("v" if voiced_next else "f")
            i += 1
            continue
        if nxt == x and x != "γ":  # double letters are said once
            i += 1
            continue
        size = 1
        sounds: list[str]
        voiced = x in _VOICED
        pair = x + nxt
        at_start = i == 0
        if pair == "μπ":
            sounds, size, voiced = (["b"] if at_start else ["m", "b"]), 2, True
        elif pair == "ντ":
            sounds, size, voiced = (["d"] if at_start else ["n", "d"]), 2, True
        elif pair in ("γκ", "γγ"):
            sounds, size, voiced = (["ɡ"] if at_start else ["ŋ", "ɡ"]), 2, True
        elif pair == "γχ":
            sounds, size = ["ŋ", "x"], 2
        elif pair == "τσ":
            sounds, size = ["t", "s"], 2
        elif pair == "τζ":
            sounds, size, voiced = ["d", "z"], 2, True
        elif x == "σ":
            sounds = ["z"] if nxt in _VOICED else ["s"]
        else:
            sounds = _CONSONANTS[x].split()
        j = i + size
        last = units[j - 1][1]
        if kind(j) == "V":
            _, vowel, stressed, can_soften = units[j]
            softens = (
                can_soften and not stressed and kind(j + 1) == "V"
                and not (last == "ρ" and kind(j - 2) == "C")  # πατριώτης
            )
            front = vowel in ("e", "i")
            if front and last in _FRONT and sounds[-1] in ("k", "ɣ", "x", "ɡ"):
                sounds[-1] = {"k": "c", "ɣ": "ʝ", "x": "ç", "ɡ": "ɟ"}[sounds[-1]]
            if softens:
                j += 1  # the i is not a vowel here
                if sounds[-1] in ("c", "ʝ", "ç", "ɟ"):
                    pass
                elif last == "λ":
                    sounds[-1] = "ʎ"
                elif last == "ν" and size == 1:
                    sounds[-1] = "ɲ"
                elif last == "μ":
                    sounds.append("ɲ")
                else:
                    sounds.append("ʝ" if voiced else "ç")
        out += sounds
        i = j
    return out or None
