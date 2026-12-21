"""Mandarin reader: pinyin syllables to sounds, by rule.

Characters are turned into pinyin by a separate tool (for example pypinyin); this module only
maps the romanization. Tones are dropped: they do not move word edges.
"""

from __future__ import annotations

import re
import unicodedata

_INITIALS = {
    "b": "p", "p": "pʰ", "m": "m", "f": "f", "d": "t", "t": "tʰ", "n": "n", "l": "l",
    "g": "k", "k": "kʰ", "h": "x", "j": "tɕ", "q": "tɕʰ", "x": "ɕ",
    "zh": "ʈʂ", "ch": "ʈʂʰ", "sh": "ʂ", "r": "ʐ", "z": "ts", "c": "tsʰ", "s": "s",
}
_INITIAL = re.compile(r"^(zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw]?)(.*)$")

# final, after spelling is normalized -> (glide, vowel, closing consonant)
_FINALS = {
    "a": ("", "a", ""), "o": ("", "ɔ", ""), "e": ("", "ɤ", ""), "ê": ("", "ɛ", ""),
    "ai": ("", "aɪ", ""), "ei": ("", "eɪ", ""), "ao": ("", "ɑʊ", ""), "ou": ("", "oʊ", ""),
    "an": ("", "a", "n"), "en": ("", "ə", "n"), "ang": ("", "ɑ", "ŋ"), "eng": ("", "ɤ", "ŋ"),
    "ong": ("", "ʊ", "ŋ"), "er": ("", "ɑɻ", ""),
    "i": ("", "i", ""), "ia": ("j", "a", ""), "ie": ("j", "ɛ", ""), "iao": ("j", "ɑʊ", ""),
    "iou": ("j", "oʊ", ""), "ian": ("j", "ɛ", "n"), "in": ("", "i", "n"),
    "iang": ("j", "ɑ", "ŋ"), "ing": ("", "i", "ŋ"), "iong": ("j", "ʊ", "ŋ"), "io": ("j", "ɔ", ""),
    "u": ("", "u", ""), "ua": ("w", "a", ""), "uo": ("w", "ɔ", ""), "uai": ("w", "aɪ", ""),
    "uei": ("w", "eɪ", ""), "uan": ("w", "a", "n"), "uen": ("w", "ə", "n"),
    "uang": ("w", "ɑ", "ŋ"), "ueng": ("w", "ə", "ŋ"),
    "ü": ("", "y", ""), "üe": ("ɥ", "œ", ""), "üan": ("ɥ", "œ", "n"), "ün": ("", "y", "n"),
    "-i": ("", "ɯ", ""),   # the vowel of zi, ci, si
    "-ir": ("", "ɨ", ""),  # the vowel of zhi, chi, shi, ri
    "m": ("", "m", ""), "n": ("", "n", ""), "ng": ("", "ŋ", ""),
    "hm": ("", "m", ""), "hng": ("", "ŋ", ""),
}
_Y = {
    "yi": "i", "ya": "ia", "ye": "ie", "yao": "iao", "you": "iou", "yan": "ian", "yin": "in",
    "yang": "iang", "ying": "ing", "yong": "iong", "yo": "io", "yu": "ü", "yue": "üe",
    "yuan": "üan", "yun": "ün",
}
_W = {
    "wu": "u", "wa": "ua", "wo": "uo", "wai": "uai", "wei": "uei", "wan": "uan", "wen": "uen",
    "wang": "uang", "weng": "ueng",
}


def _split(base: str) -> tuple[str, str] | None:
    """'zhong' -> ('zh', 'ong'); 'yu' -> ('', 'ü'); None if it is not a pinyin syllable."""
    if base in ("m", "n", "ng", "hm", "hng"):
        return "", base
    if base in ("ê", "eh"):
        return "", "ê"
    if base in _Y:
        return "", _Y[base]
    if base in _W:
        return "", _W[base]
    initial, final = _INITIAL.match(base).groups()
    if initial in ("y", "w"):
        return None
    if initial in ("j", "q", "x") and final.startswith("u"):
        final = "ü" + final[1:]
    if initial and final == "iu":
        final = "iou"
    elif initial and final == "ui":
        final = "uei"
    elif initial and final == "un":
        final = "uen" if initial not in ("j", "q", "x") else "ün"
    if final == "i" and initial in ("z", "c", "s"):
        final = "-i"
    elif final == "i" and initial in ("zh", "ch", "sh", "r"):
        final = "-ir"
    if initial in ("b", "p", "m", "f") and final == "o":
        final = "uo"
    return (initial, final) if final in _FINALS else None


def _plain(syllable: str) -> str:
    """Lower case, tone digit and tone marks removed, ü kept."""
    s = str(syllable).strip().lower().replace("u:", "ü").replace("v", "ü")
    s = unicodedata.normalize("NFD", s).replace("u\u0308", "\0")  # keep ü apart from the tone marks
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.replace("\0", "ü").rstrip("012345")


def read_pinyin(syllable: str) -> list[str] | None:
    """Sounds of one pinyin syllable ("zhong1", "zhōng", "lü4", "huar1"), or None if it is not pinyin."""
    base = _plain(syllable)
    if not base:
        return None
    parts = _split(base)
    r_ending = False
    if parts is None and base.endswith("r") and len(base) > 1:  # huar, wanr
        parts = _split(base[:-1])
        r_ending = True
    if parts is None:
        return None
    initial, final = parts
    glide, vowel, closing = _FINALS[final]
    if glide == "j" and not initial and final in ("iou", "iong"):
        glide = "y"  # you, yong
    if final == "eng" and initial in ("sh", "r", "h"):
        vowel = "ə"
    out = [_INITIALS[initial]] if initial else []
    out += [s for s in (glide, vowel, closing) if s]
    if r_ending:
        out.append("ɻ")
    return out
