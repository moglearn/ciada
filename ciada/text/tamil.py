"""Tamil reader: a written word to sounds, by rule.

Tamil script has one letter for each stop, and whether it is said voiced depends on where it
stands: voiceless at the start of a word and when doubled, voiced between vowels and after a
nasal. Doubled letters are written out as one sound.
"""

from __future__ import annotations

import unicodedata

_PULLI = "\u0bcd"
_INDEPENDENT = {
    "அ": ["ʌ"], "ஆ": ["ɑ"], "இ": ["ɨ"], "ஈ": ["i"], "உ": ["ɯ"], "ஊ": ["u"], "எ": ["e"], "ஏ": ["e"],
    "ஐ": ["ʌ", "ɪ̯"], "ஒ": ["o"], "ஓ": ["o"], "ஔ": ["ʌ", "ʋ"],
}
_SIGNS = {
    "ா": ["ɑ"], "ி": ["ɨ"], "ீ": ["i"], "ு": ["ɯ"], "ூ": ["u"], "ெ": ["e"], "ே": ["e"],
    "ை": ["ʌ", "ɪ̯"], "ொ": ["o"], "ோ": ["o"], "ௌ": ["ʌ", "ʋ"],
}
# stops: (voiceless, voiced)
_STOPS = {"க": ("k", "ɡ"), "ட": ("ʈ", "ɖ"), "த": ("t̪", "d̪"), "ப": ("p", "b")}
_OTHER = {
    "ங": "ŋ", "ச": "s", "ஞ": "ɲ", "ண": "ɳ", "ந": "n̪", "ம": "m", "ய": "j", "ர": "ɾ̪", "ல": "l̪",
    "வ": "ʋ", "ழ": "ɻ", "ள": "ɭ", "ற": "r", "ன": "n", "ஜ": "d͡ʑ", "ஷ": "ʂ", "ஸ": "s", "ஹ": "h",
}
_NASAL_BEFORE = {"க": "ங", "ட": "ண", "த": "ந", "ப": "ம"}  # the nasal after which each stop is voiced


def read_tamil(word: str) -> list[str] | None:
    """Sounds of one Tamil word, or None if it holds anything but Tamil letters."""
    s = unicodedata.normalize("NFC", str(word).strip())
    if not s:
        return None
    # letters: (consonant or "", vowel sounds or None for a consonant with no vowel)
    items: list[tuple[str, list[str] | None]] = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch in _INDEPENDENT:
            items.append(("", list(_INDEPENDENT[ch])))
            i += 1
        elif ch in _STOPS or ch in _OTHER:
            nxt = s[i + 1] if i + 1 < n else ""
            if nxt == _PULLI:
                items.append((ch, None))
                i += 2
            elif nxt in _SIGNS:
                items.append((ch, list(_SIGNS[nxt])))
                i += 2
            else:
                items.append((ch, ["ʌ"]))
                i += 1
        elif ch == "ஃ":
            i += 1
        else:
            return None
    out: list[str] = []
    count = len(items)
    for k, (cons, vowel) in enumerate(items):
        before = items[k - 1] if k else None
        after = items[k + 1] if k + 1 < count else None
        if not cons:
            out.append("ʔ")  # a vowel letter starts with a glottal stop
        elif vowel is None and after and after[0] == cons:
            continue  # doubled letter: said once, by the second
        elif vowel is None and cons == "ற" and after and after[0] == "ற":
            continue
        elif cons in _STOPS:
            voiceless, voiced = _STOPS[cons]
            if before is None:
                out.append(voiceless)
            elif before[1] is not None:  # after a vowel
                out.append(voiced if vowel is not None else voiceless)
            elif before[0] == _NASAL_BEFORE[cons] or (cons == "ப" and before[0] == "ன"):
                if cons == "ப" and before[0] == "ன" and out and out[-1] == "n":
                    out[-1] = "m"
                out.append(voiced)
            else:
                out.append(voiceless)
        elif cons == "ற":
            if before and before[1] is None and before[0] == "ற":
                out += ["ʈ", "ɾ"]
            else:
                out.append("r")
        elif cons == "ச" and before and before[1] is None and before[0] == "ஞ":
            out.append("d͡ʑ")
        else:
            out.append(_OTHER[cons])
        if vowel:
            last_letter = k + 1 == count
            if last_letter and vowel == ["ʌ"]:
                out.append("a")
            elif last_letter and vowel == ["ɨ"]:
                out.append("i")
            else:
                out += vowel
    return out or None
