"""Korean reader: Hangul to sounds, by rule.

Each Hangul block is taken apart into its opening consonant, vowel and closing consonants, and
the standard sound changes between blocks are applied: a closing consonant moves onto a following
vowel, closing consonants reduce to seven sounds, stops turn nasal before a nasal, plain
consonants tense after a stop, and plain stops are voiced between voiced sounds.
"""

from __future__ import annotations

_LEADS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_VOWELS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_TAILS = [""] + "ㄱ ㄲ ㄳ ㄴ ㄵ ㄶ ㄷ ㄹ ㄺ ㄻ ㄼ ㄽ ㄾ ㄿ ㅀ ㅁ ㅂ ㅄ ㅅ ㅆ ㅇ ㅈ ㅊ ㅋ ㅌ ㅍ ㅎ".split()

_VOWEL_SOUNDS = {
    "ㅏ": ["a̠"], "ㅐ": ["ɛ̝"], "ㅑ": ["j", "a̠"], "ㅒ": ["j", "ɛ̝"], "ㅓ": ["ʌ̹"], "ㅔ": ["e̞"],
    "ㅕ": ["j", "ʌ̹"], "ㅖ": ["j", "e̞"], "ㅗ": ["o̞"], "ㅘ": ["w", "a̠"], "ㅙ": ["w", "ɛ̝"],
    "ㅚ": ["w", "e̞"], "ㅛ": ["j", "o̞"], "ㅜ": ["u"], "ㅝ": ["w", "ʌ̹"], "ㅞ": ["w", "e̞"],
    "ㅟ": ["w", "i"], "ㅠ": ["j", "u"], "ㅡ": ["ɯ"], "ㅢ": ["ɰ", "i"], "ㅣ": ["i"],
}
_FRONT = set("ㅣㅑㅒㅕㅖㅛㅠㅟ")  # ㅅ is said further back before these

# closing consonants written as two letters: (what stays, what can move onto a following vowel)
_PAIRS = {
    "ㄳ": ("ㄱ", "ㅅ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("ㄴ", "ㅎ"), "ㄺ": ("ㄹ", "ㄱ"), "ㄻ": ("ㄹ", "ㅁ"),
    "ㄼ": ("ㄹ", "ㅂ"), "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"), "ㅀ": ("ㄹ", "ㅎ"),
    "ㅄ": ("ㅂ", "ㅅ"),
}
# what a closing pair reduces to when nothing moves
_PAIR_ALONE = {
    "ㄳ": "ㄱ", "ㄵ": "ㄴ", "ㄶ": "ㄴ", "ㄺ": "ㄱ", "ㄻ": "ㅁ", "ㄼ": "ㄹ", "ㄽ": "ㄹ", "ㄾ": "ㄹ",
    "ㄿ": "ㅂ", "ㅀ": "ㄹ", "ㅄ": "ㅂ",
}
_CLOSE = {}  # closing letter -> one of k t p n m ŋ l
for _letters, _c in (("ㄱㄲㅋ", "k"), ("ㄷㅅㅆㅈㅊㅌㅎ", "t"), ("ㅂㅍ", "p"), ("ㄴ", "n"), ("ㅁ", "m"), ("ㅇ", "ŋ"), ("ㄹ", "l")):
    for _l in _letters:
        _CLOSE[_l] = _c
_CLOSE_SOUND = {"k": "k̚", "t": "t̚", "p": "p̚", "n": "n", "m": "m", "ŋ": "ŋ", "l": "ɭ"}
_NASALIZED = {"k": "ŋ", "t": "n", "p": "m"}
_ASPIRATED = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ", "ㅈ": "ㅊ"}
_TENSED = {"ㄱ": "ㄲ", "ㄷ": "ㄸ", "ㅂ": "ㅃ", "ㅅ": "ㅆ", "ㅈ": "ㅉ"}
_VOICED = {"ㄱ": "ɡ", "ㄷ": "d", "ㅂ": "b", "ㅈ": "d͡ʑ"}
_OPEN = {
    "ㄱ": "k", "ㄲ": "k͈", "ㄴ": "n", "ㄷ": "t", "ㄸ": "t͈", "ㅁ": "m", "ㅂ": "p", "ㅃ": "p͈",
    "ㅈ": "t͡ɕ", "ㅉ": "t͡ɕ͈", "ㅊ": "t͡ɕʰ", "ㅋ": "kʰ", "ㅌ": "tʰ", "ㅍ": "pʰ",
}


def _blocks(word: str) -> list[list[str]] | None:
    out = []
    for ch in word:
        code = ord(ch) - 0xAC00
        if not 0 <= code < 11172:
            return None
        out.append([_LEADS[code // 588], _VOWELS[code % 588 // 28], _TAILS[code % 28]])
    return out


def read_hangul(word: str) -> list[str] | None:
    """Sounds of one word written in Hangul, or None if it holds anything else."""
    blocks = _blocks(str(word).strip())
    if not blocks:
        return None
    n = len(blocks)
    # 1. between blocks: move a closing consonant onto a following vowel; h merges with stops
    for i in range(n):
        lead, vowel, tail = blocks[i]
        nxt = blocks[i + 1] if i + 1 < n else None
        if not tail:
            continue
        stay, mover = _PAIRS.get(tail, ("", tail))
        if nxt is not None and nxt[0] == "ㅇ" and mover != "ㅇ":
            if mover == "ㅎ":  # silent before a vowel; what stayed moves instead
                nxt[0], blocks[i][2] = (stay or "ㅇ"), ""
            else:
                if mover == "ㄷ" and nxt[1] == "ㅣ":
                    mover = "ㅈ"
                elif mover == "ㅌ" and nxt[1] == "ㅣ":
                    mover = "ㅊ"
                nxt[0], blocks[i][2] = mover, stay
        elif nxt is not None and mover == "ㅎ" and nxt[0] in _ASPIRATED:
            nxt[0], blocks[i][2] = _ASPIRATED[nxt[0]], stay
        elif nxt is not None and nxt[0] == "ㅎ" and mover in _ASPIRATED:
            nxt[0], blocks[i][2] = _ASPIRATED[mover], stay
        elif tail in _PAIR_ALONE:
            blocks[i][2] = _PAIR_ALONE[tail]
    # 2. sounds
    out: list[str] = []
    before = None  # how the block before closed: k t p n m ŋ l, "" for a vowel, None at word start
    for i, (lead, vowel, tail) in enumerate(blocks):
        close = _CLOSE.get(tail, "") if tail else ""
        nxt_lead = blocks[i + 1][0] if i + 1 < n else None
        if before in ("k", "t", "p") and lead in _TENSED:
            lead = _TENSED[lead]
        voiced_before = before is not None and before not in ("k", "t", "p")
        if lead == "ㅇ":
            pass
        elif lead == "ㄹ":
            if before in ("l", "n"):
                out.append("ɭ")
            elif before in ("m", "ŋ", "k", "t", "p"):
                out.append("n")
            else:
                out.append("ɾ")
        elif lead in ("ㅅ", "ㅆ"):
            front = vowel in _FRONT
            out.append(("ɕ" if front else "s") + ("ʰ" if lead == "ㅅ" else "͈"))
        elif lead == "ㅎ":
            out.append("ɦ" if voiced_before else "h")
        elif lead in _VOICED and voiced_before:
            out.append(_VOICED[lead])
        else:
            out.append(_OPEN[lead])
        out += _VOWEL_SOUNDS[vowel]
        if close:
            if close in _NASALIZED and nxt_lead in ("ㄴ", "ㅁ", "ㄹ"):
                close = _NASALIZED[close]
            elif close == "n" and nxt_lead == "ㄹ":
                close = "l"
            if close == "l" and nxt_lead == "ㄴ":
                blocks[i + 1][0] = "ㄹ"  # l + n is said as a long l
            out.append(_CLOSE_SOUND[close])
        before = close
    return out
