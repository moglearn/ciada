"""Spanish reader: a written word to sounds, by rule.

Spanish spelling gives the sounds directly. The rules that need care are the soft b, d and g
between vowels, the two r sounds, and i and u turning into glides next to another vowel.
"s", "z" and soft "c" are all read as s.
"""

from __future__ import annotations

import unicodedata

_PLAIN = {"á": "a", "é": "e", "ó": "o"}
_VOWELS = set("aeiouíúü")
_CONSONANTS = set("bcdfghjklmnñpqrstvwxyz")
_STRONG = set("aeo")


def read_spanish(word: str) -> list[str] | None:
    """Sounds of one Spanish word ("tiempo", "llorando"), or None if it holds anything but Spanish letters."""
    w = unicodedata.normalize("NFC", str(word).strip().lower())
    w = "".join(_PLAIN.get(ch, ch) for ch in w if ch not in "'’-")
    if w.startswith(("méxic", "mexic", "texa", "oaxac")):  # an old spelling of the sound of j
        w = w.replace("x", "j")
    if not w or not all(ch in _VOWELS or ch in _CONSONANTS for ch in w):
        return None
    if w == "y":
        return ["i"]
    out: list[str] = []
    n = len(w)
    at = lambda k: w[k] if 0 <= k < n else ""
    is_v = lambda ch: ch != "" and ch in _VOWELS
    i = 0
    while i < n:
        c, nxt, prev = at(i), at(i + 1), at(i - 1)
        after_nasal = prev in ("n", "m")
        soft_next = nxt in ("e", "i", "é", "í")
        if c in "aeo":
            out.append(c)
        elif c in "íú":
            out.append("i" if c == "í" else "u")
        elif c == "i":
            out.append("j" if is_v(nxt) and nxt not in ("i", "í") else "i")  # a glide only before a vowel
        elif c in "uü":
            out.append("w" if is_v(nxt) or (nxt == "y" and i + 2 == n) else "u")
        elif c == "y":
            out.append("ʝ" if is_v(nxt) else "i")
        elif c in "bv":
            out.append("b" if i == 0 or after_nasal else "β")
        elif c == "d":
            out.append("d" if i == 0 or prev in ("n", "l") else "ð")
        elif c == "g":
            if soft_next:
                out.append("x")
            else:
                out.append("ɡ" if i == 0 or after_nasal else "ɣ")
                if nxt == "u" and at(i + 2) in ("e", "i", "é", "í"):
                    i += 1  # the u of gue, gui is silent
        elif c == "c":
            if nxt == "h":
                out += ["t", "ʃ"]; i += 1
            else:
                out.append("s" if soft_next else "k")
        elif c == "q":
            out.append("k")
            if nxt == "u":
                i += 1
        elif c == "l":
            if nxt == "l":
                out.append("ʎ"); i += 1
            else:
                out.append("l")
        elif c == "r":
            if nxt == "r":
                out.append("r"); i += 1
            else:
                out.append("r" if i == 0 or prev in ("n", "l", "s") else "ɾ")
        elif c == "n":
            if nxt in ("b", "v", "p", "f", "m"):
                out.append("m")
            elif nxt in ("g", "j"):
                out.append("ŋ")
            else:
                out.append("n")
        elif c == "s":
            out.append("z" if nxt in ("b", "v", "d", "g", "m", "n", "l", "r") and not (nxt == "g" and at(i + 2) in ("e", "i")) else "s")
        elif c == "x":
            out += ["k", "s"]
        elif c == "h":
            pass
        else:
            out.append({"f": "f", "j": "x", "k": "k", "m": "m", "ñ": "ɲ", "p": "p", "t": "t", "w": "w", "z": "s"}[c])
        i += 1
    return out or None
