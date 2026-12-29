"""Japanese reader: kana to sounds, by rule.

The input is a word's reading in hiragana or katakana, written as it is said (particle は as ワ).
Kanji are turned into kana by a separate tool. Long vowels are returned as one vowel unless
`keep_length` is set: length does not move word edges.
"""

from __future__ import annotations

import unicodedata

_CONSONANTS = {
    "k": "k", "g": "g", "s": "s", "sh": "ʃ", "z": "z", "j": "dʒ", "t": "t", "ch": "tʃ", "ts": "ts",
    "d": "d", "n": "n", "h": "h", "f": "f", "b": "b", "p": "p", "m": "m", "y": "j", "r": "r",
    "w": "w", "v": "v", "ny": "ɲ",
}
# consonant + y, said as two sounds
_WITH_GLIDE = {"ky": "k", "gy": "g", "hy": "h", "by": "b", "py": "p", "my": "m", "ry": "r", "dy": "d", "ty": "t", "fy": "f"}

_SMALL = set("ャュョァィゥェォヮ")
_NASAL, _STOP = "N", "Q"  # ン and ッ

_ROWS = {
    "": "アイウエオ", "k": "カキクケコ", "g": "ガギグゲゴ", "s": "サ_スセソ", "z": "ザ_ズゼゾ",
    "t": "タ__テト", "d": "ダ__デド", "n": "ナニヌネノ", "h": "ハヒ_ヘホ", "b": "バビブベボ",
    "p": "パピプペポ", "m": "マミムメモ", "y": "ヤ_ユ_ヨ", "r": "ラリルレロ", "w": "ワ____",
}
_KANA: dict[str, tuple[str, str]] = {}
for _c, _row in _ROWS.items():
    for _k, _v in zip(_row, "aiueo"):
        if _k != "_":
            _KANA[_k] = (_c, _v)
_KANA.update({
    "シ": ("sh", "i"), "ジ": ("j", "i"), "チ": ("ch", "i"), "ヂ": ("j", "i"), "ツ": ("ts", "u"),
    "ヅ": ("z", "u"), "フ": ("f", "u"), "ヲ": ("", "o"), "ン": ("", _NASAL), "ッ": ("", _STOP),
    "ヴ": ("v", "u"), "ヰ": ("", "i"), "ヱ": ("", "e"), "ヮ": ("w", "a"),
    "ァ": ("", "a"), "ィ": ("", "i"), "ゥ": ("", "u"), "ェ": ("", "e"), "ォ": ("", "o"),
    "ャ": ("y", "a"), "ュ": ("y", "u"), "ョ": ("y", "o"),
})
for _base, _c in (("キ", "ky"), ("ギ", "gy"), ("ニ", "ny"), ("ヒ", "hy"), ("ビ", "by"), ("ピ", "py"),
                  ("ミ", "my"), ("リ", "ry"), ("シ", "sh"), ("ジ", "j"), ("チ", "ch"), ("ヂ", "j")):
    for _s, _v in (("ャ", "a"), ("ュ", "u"), ("ョ", "o")):
        _KANA[_base + _s] = (_c, _v)
for _base, _c in (("シ", "sh"), ("ジ", "j"), ("チ", "ch")):
    _KANA[_base + "ェ"] = (_c, "e")
_KANA["イェ"] = ("y", "e")
for _base, _c in (("ウ", "w"), ("ヴ", "v"), ("フ", "f"), ("ツ", "ts")):  # loanword spellings
    for _s, _v in (("ァ", "a"), ("ィ", "i"), ("ェ", "e"), ("ォ", "o")):
        _KANA[_base + _s] = (_c, _v)
_KANA.update({
    "ティ": ("t", "i"), "ディ": ("d", "i"), "トゥ": ("t", "u"), "ドゥ": ("d", "u"),
    "テュ": ("ty", "u"), "デュ": ("dy", "u"), "スィ": ("s", "i"), "ズィ": ("z", "i"),
    "クァ": ("kw", "a"), "クィ": ("kw", "i"), "クェ": ("kw", "e"), "クォ": ("kw", "o"),
    "クヮ": ("kw", "a"), "グァ": ("gw", "a"), "グヮ": ("gw", "a"),
    "フュ": ("fy", "u"), "ヴュ": ("by", "u"),
})


def _katakana(s: str) -> str:
    if any("ｦ" <= c <= "ﾟ" for c in s):  # half-width kana
        s = unicodedata.normalize("NFKC", s)
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else ("ヴ" if c == "ゔ" else c) for c in s)


def _moras(kana: str) -> list[str]:
    out: list[str] = []
    for ch in kana:
        if ch in _SMALL and out:
            out[-1] += ch
        elif "ァ" <= ch <= "ヺ" or ch == "ー":
            out.append(ch)
    return out


def _nasal(next_consonant: str | None) -> str:
    """ン takes its place from the sound after it."""
    if next_consonant in ("p", "b", "m", "py", "by", "my"):
        return "m"
    if next_consonant in ("t", "d", "n", "ts", "ch", "j", "z", "r", "ny", "ty", "dy", "ry"):
        return "n"
    return "ŋ"


def _doubled(consonant: str) -> str:
    return consonant[0] + consonant  # kk, ʃʃ, ttʃ


def long_after(kana: str) -> str:
    """The vowel, in katakana, that a length mark after this kana makes long."""
    moras = _moras(_katakana(kana))
    vowels = (cv[1] for m in reversed(moras) if m != "ー" and (cv := _KANA.get(m) or _KANA.get(m[0])))
    return dict(zip("aiueo", "アイウエオ"))[next((v for v in vowels if v in "aiueo"), "a")]


def read_kana(word: str, *, keep_length: bool = False) -> list[str] | None:
    """Sounds of one word given in kana, or None if it holds no kana at all."""
    pairs: list[tuple[str, str, str]] = []  # (kana, consonant, vowel) per mora
    previous: tuple[str, str] | None = None
    for mora in _moras(_katakana(str(word))):
        if mora == "ー":
            cv = ("", previous[1] if previous is not None and previous[1] != _STOP else "a")
        else:
            cv = _KANA.get(mora) or _KANA.get(mora[0])
            if cv is None:
                continue
        previous = cv
        pairs.append((mora, *cv))
    if not pairs:
        return None

    out: list[str] = []
    nucleus = -1  # where the last mora's vowel (or ン) sits in `out`
    double_next = False
    for i, (kana, consonant, vowel) in enumerate(pairs):
        next_consonant = pairs[i + 1][1] if i + 1 < len(pairs) else None
        if vowel == _STOP:
            if next_consonant:
                double_next = True  # ッ doubles the consonant after it
            elif nucleus >= 0:
                out.append("ʔ")  # word-final ッ
            continue
        repeats = (
            not consonant and vowel in "aiueo" and not double_next
            and nucleus >= 0 and out[nucleus] == vowel
        )
        if (kana == "ー" or repeats) and nucleus >= 0:  # long vowel: one sound
            if not out[nucleus].endswith("ː"):
                out[nucleus] += "ː"
            continue
        sounds: list[str] = []
        if vowel == _NASAL:
            sounds.append(_nasal(next_consonant))
        else:
            if consonant:
                if consonant in _WITH_GLIDE:
                    sounds += [_WITH_GLIDE[consonant], "j"]
                else:
                    sounds.append(_CONSONANTS.get(consonant, consonant))
            sounds.append(vowel)
        if double_next:
            if len(sounds) > 1:
                sounds[0] = _doubled(sounds[0])
            double_next = False
        nucleus = len(out) + len(sounds) - 1
        out += sounds
    if not keep_length:
        out = [s[:-1] if s.endswith("ː") else s for s in out]
    return out or None
