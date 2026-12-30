"""An alignment written as a file other programs read: subtitles, Praat, Audacity, tables."""

from __future__ import annotations

import csv
import io
import json
import os
import unicodedata
from dataclasses import replace

LINE = 42  # letters on one line of a subtitle, which has two at most
LONGEST = 6.0  # seconds one subtitle stays
PAUSE = 0.7  # seconds of silence that end one
_ENDS = tuple(".!?…。！？؟۔।։።፧។။")
_QUOTES = "\"'“”‘’…"


def _unspaced(char: str) -> bool:
    """Written without spaces: Chinese, Japanese, Thai, Lao, Burmese, Khmer, and the wide punctuation of the first two."""
    c = ord(char)
    return 0x0E00 <= c < 0x0F00 or 0x1000 <= c < 0x10A0 or 0x1780 <= c < 0x1800 or 0x3000 <= c < 0x3100 or 0xFF00 <= c < 0xFFF0 or 0x3400 <= c < 0xA000 or 0x20000 <= c < 0x32000


def _gap(before: str, after: str) -> str:
    """What stands between two words: a space, but not within writing that has none, nor beside its wide punctuation."""
    a, b = before[-1], after[0]
    if a in _QUOTES or b in _QUOTES:  # English and Chinese share these: what they stand beside tells
        a, b = before.rstrip(_QUOTES)[-1:] or b, after.lstrip(_QUOTES)[:1] or a
        if a in _QUOTES or b in _QUOTES:
            a = b = next((c for c in (a, b) if c not in _QUOTES), " ")
    wide = lambda c: 0x3000 <= ord(c) < 0x3040 or 0xFF00 <= ord(c) < 0xFF66
    return "" if _unspaced(a) and _unspaced(b) or wide(a) or wide(b) else " "


def join(words: list[str]) -> str:
    out = ""
    for w in words:
        out += _gap(out, w) + w if out else w
    return out


def _wrap(text: str) -> str:
    """Two lines of about the same length when one is not enough. Chinese characters and the like are twice as wide."""
    if sum(2 if _unspaced(c) else 1 for c in text) <= LINE:
        return text
    cuts = [i for i in range(1, len(text)) if text[i] == " " or _unspaced(text[i - 1]) and _unspaced(text[i])]
    if not cuts:
        return text
    cut = min(cuts, key=lambda i: abs(i - len(text) / 2))
    return text[:cut] + "\n" + text[cut:].lstrip()


def _fits(text: str) -> bool:
    return all(sum(2 if _unspaced(c) else 1 for c in line) <= LINE for line in _wrap(text).split("\n"))


def _ends_sentence(word: str) -> bool:
    word = word.rstrip("\"'“”’»)]」』）")
    return word.endswith(_ENDS) or word.endswith((";", "\u037e")) and any("Ͱ" <= c <= "Ͽ" or "ἀ" <= c <= "῾" for c in word[:-1])  # a Greek question


def captions(words) -> list[list]:
    """The words that were said, cut into subtitles: at the end of a sentence, at a pause, or when one is full."""
    out: list[list] = []
    ended, opening = False, ""
    for w in words:
        if not w.said:
            if any(c.isalnum() for c in w.text):
                ended |= _ends_sentence(w.text)
            elif w.text and (unicodedata.category(w.text[0]) in ("Ps", "Pi") or w.text[0] in "¿¡"):
                opening += w.text
            elif out:  # a mark given as an item of its own belongs to the word before it
                before = out[-1][-1]
                out[-1][-1] = replace(before, text=before.text + (" " if unicodedata.category(w.text[:1] or ".") == "Pd" else "") + w.text)
            continue
        if opening:
            w, opening = replace(w, text=opening + w.text), ""
        last = out[-1] if out else None
        if (
            last is None
            or ended
            or w.start - last[-1].end > PAUSE
            or w.end - last[0].start > LONGEST
            or not _fits(join([x.text for x in last] + [w.text]))
            or _ends_sentence(last[-1].text)
        ):
            out.append([w])
        else:
            last.append(w)
        ended = False
    return out


def _clock(t: float, point: str) -> str:
    ms = max(0, round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{point}{ms % 1000:03d}"


def srt(a) -> str:
    rows = [f"{i}\n{_clock(c[0].start, ',')} --> {_clock(c[-1].end, ',')}\n{_wrap(join([w.text for w in c]))}\n" for i, c in enumerate(captions(a.words), 1)]
    return "\n".join(rows)


def vtt(a) -> str:
    """WebVTT with a time before each word, so a player can light the words up as they are said."""
    safe = lambda t: t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    rows = ["WEBVTT\n"]
    for c in captions(a.words):
        text = safe(c[0].text)
        for before, w in zip(c, c[1:]):
            text += f"{_gap(before.text, w.text)}<{_clock(w.start, '.')}>{safe(w.text)}"
        rows.append(f"{_clock(c[0].start, '.')} --> {_clock(c[-1].end, '.')}\n{text}\n")
    return "\n".join(rows)


def labels(a) -> str:
    """Audacity's label track: start, end, word."""
    return "".join(f"{w.start:.4f}\t{w.end:.4f}\t{w.text}\n" for w in a.words if w.said)


def table(a) -> str:
    f = io.StringIO()
    rows = csv.writer(f, lineterminator="\n")
    rows.writerow(["word", "start", "end", "start_margin", "end_margin", "said", "sounds"])
    n = lambda v: "" if v is None else f"{v:.4f}"
    for w in a.words:
        rows.writerow([w.text, n(w.start), n(w.end), n(w.start_margin), n(w.end_margin), str(w.said).lower(), " ".join(s.ipa for s in w.sounds)])
    return f.getvalue()


def plain_data(a) -> str:
    return json.dumps(a.to_dict(), ensure_ascii=False, indent=1) + "\n"


WRITERS = {".json": plain_data, ".srt": srt, ".vtt": vtt, ".textgrid": lambda a: a.to_textgrid(), ".csv": table, ".txt": labels}


def writer(path):
    """What writes the kind of file that a name ends in."""
    kind = os.path.splitext(os.fspath(path))[1].lower()
    if kind not in WRITERS:
        raise ValueError(f"cannot tell the format from {os.fspath(path)!r}: end the name in one of {', '.join(sorted(WRITERS))}")
    return WRITERS[kind]


def save(a, path) -> None:
    text = writer(path)(a)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
