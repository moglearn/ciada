"""`align`: a recording and what was said in, the time of every word and sound out."""

from __future__ import annotations

import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

from . import check as checks
from . import letters, long, network, search, speech
from .audio import SAMPLE_RATE, load_audio, raise_by
from .sounds import symbol, unit_table, units
from .text import LANGUAGES as RULE_LANGUAGES
from .text import fill_unreadable, insert_vowels, sounds_for, simple

LONG = 30.0  # seconds; a longer recording is lined up roughly first and searched in pieces
VOWELS_BY_EAR = ("ar", "ur", "fa", "ps", "sd", "he")  # scripts that leave short vowels out
VOWELS_TRIED = {"fa": ("a", "e", "o"), "he": ("a", "e", "i", "o", "u"), "ps": ("a", "ə", "i", "u")}  # a, i, u elsewhere


@dataclass
class Sound:
    ipa: str
    start: float
    end: float


@dataclass
class Word:
    """One word of the text.

    start, end: seconds, or None when the word was not found in the audio (`said` is False).
    start_margin, end_margin: how far off the edge may be, in seconds. On recordings with
    hand-placed edges, about four real edges in five lay within this distance.
    """

    text: str
    start: float | None
    end: float | None
    start_margin: float | None = None
    end_margin: float | None = None
    said: bool = True
    sounds: list[Sound] = field(default_factory=list)


@dataclass
class Alignment:
    """words: every word of the text, in order. uncovered: (start, end) of speech the text does not
    have, reported for recordings longer than 30 s. duration: seconds of audio."""

    words: list[Word]
    uncovered: list[tuple[float, float]]
    duration: float

    def to_dict(self) -> dict:
        return asdict(self)

    def to_textgrid(self) -> str:
        """The alignment as a Praat TextGrid with a "words" and a "sounds" tier. Words that were not said are left out."""

        def tier(name: str, marks: list[tuple[float, float, str]]) -> list[str]:
            rows, at = [], 0.0
            for a, b, label in marks:  # Praat wants the whole time line covered, so pauses become empty intervals
                a, b = max(a, at), max(b, max(a, at))
                if a > at + 1e-6:
                    rows.append((at, a, ""))
                if b > a + 1e-6:
                    rows.append((a, b, label))
                    at = b
            if self.duration > at + 1e-6:
                rows.append((at, self.duration, ""))
            out = [f'        class = "IntervalTier"', f'        name = "{name}"', "        xmin = 0", f"        xmax = {self.duration:.4f}",
                   f"        intervals: size = {len(rows)}"]  # fmt: skip
            for i, (a, b, label) in enumerate(rows, 1):
                text = label.replace('"', '""')
                out += [f"        intervals [{i}]:", f"            xmin = {a:.4f}", f"            xmax = {b:.4f}", f'            text = "{text}"']
            return out

        said = [w for w in self.words if w.said]
        tiers = [tier("words", [(w.start, w.end, w.text) for w in said]), tier("sounds", [(s.start, s.end, s.ipa) for w in said for s in w.sounds])]
        head = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {self.duration:.4f}", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
        for i, t in enumerate(tiers, 1):
            head += [f"    item [{i}]:"] + t
        return "\n".join(head) + "\n"


def split(text: str, language: str | None = None) -> list[str]:
    """Words of a sentence: split at spaces, tokens without a letter or digit dropped.

    Chinese is written without spaces, so there every character is a word. Japanese is cut into
    words by pyopenjtalk when it has no spaces, and Thai by pythainlp (`pip install ciada[th]`);
    to cut Thai yourself, give its words as a list.
    """
    lettered = lambda t: any(unicodedata.category(c)[0] in "LN" or c in "۽۾" for c in t)  # the two Sindhi signs are words
    code = (language or "").split("-")[0].lower()
    if code == "ja" and " " not in text.strip() and "\u3000" not in text:
        from .text.reader import japanese_morphemes

        return [written for written, _ in japanese_morphemes(text)]
    tokens = [t for t in text.split() if lettered(t)]
    if code in ("zh", "yue"):
        tokens = [c for t in tokens for c in t if unicodedata.category(c)[0] in "LN"]
    if code == "th":
        try:
            from pythainlp.tokenize import word_tokenize
        except ImportError:
            raise ImportError("Thai is written without spaces: install pythainlp (pip install ciada[th]) or give the words as a list") from None
        tokens = [w for t in tokens for w in word_tokenize(t, engine="newmm", keep_whitespace=False) if lettered(w)]
    return tokens


def _monotone(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    start = np.maximum.accumulate(start)
    end = end.copy()
    end[:-1] = np.minimum(end[:-1], start[1:])
    return start, np.maximum(end, start)


def _build(words, word_sounds, said, start, end, start_spread, end_spread) -> list[Word]:
    """start, end, spreads: one value per sound of the words that were said, in order."""
    if not len(start):
        return [Word(text, None, None, said=False) for text in words]
    start, end = _monotone(np.asarray(start, float), np.asarray(end, float))
    out, k = [], 0
    for text, sounds, ok in zip(words, word_sounds, said):
        if not ok:
            out.append(Word(text, None, None, said=False))
            continue
        n = len(sounds)
        margins = [None, None]
        if start_spread is not None and np.isfinite(start_spread[k]):
            margins = [checks.ranges(start_spread[k])[1], checks.ranges(end_spread[k + n - 1])[1]]
        out.append(Word(text, round(float(start[k]), 4), round(float(end[k + n - 1]), 4), margins[0], margins[1], True,
                        [Sound(s, round(float(start[k + i]), 4), round(float(end[k + i]), 4)) for i, s in enumerate(sounds)]))  # fmt: skip
        k += n
    return out


def _flat(word_sounds):
    return [s for w in word_sounds for s in w], [i for i, w in enumerate(word_sounds) for _ in w]


def languages() -> tuple[str, ...]:
    """Languages with a reader of their own. Text in any other language is read letter by letter
    at the commonest value of each letter (see `ciada.text.simple.read_any`), or pass `sounds=`."""
    return tuple(sorted(set(RULE_LANGUAGES) | set(simple.LANGUAGES) | set(letters.LANGUAGES())))


def _spans(word_sounds, path) -> list[tuple[float, float]]:
    """(start, end) of each word on a path over its sounds."""
    out, k = [], 0
    for w in word_sounds:
        out.append((path.start[k], path.end[k + len(w) - 1]))
        k += len(w)
    return out


def bare(word: str) -> str:
    """The word without the punctuation written against it: "Вас," -> "Вас", "(hello)" -> "hello"."""
    keep = [i for i, c in enumerate(word) if unicodedata.category(c)[0] in "LMN"]
    return word[keep[0] : keep[-1] + 1] if keep else word


def _vowels_by_ear(language: str, words: Sequence[str]) -> bool:
    """Arabic and Urdu always; any language without a reader of its own when its text is in Arabic or Hebrew script."""
    code = language.split("-")[0].lower()
    if code in VOWELS_BY_EAR:
        return True
    if code in RULE_LANGUAGES or code in simple.LANGUAGES or code in letters.LANGUAGES():
        return False
    letters_ = [c for w in words for c in str(w) if c.isalpha()]
    abjad = sum(0x0590 <= ord(c) <= 0x08FF or 0xFB1D <= ord(c) <= 0xFEFC for c in letters_)
    return bool(letters_) and abjad > len(letters_) / 2


def _foreign_name(word: str, own=None) -> list[str] | None:
    """A word the language's reader could not read because it is in Latin letters, most often a name:
    its letters at their commonest values. A word that mixes the two (a Latin name with an ending in
    the language's own script) is read piece by piece, `own` reading the pieces in its script.
    Short all-consonant runs are left alone: they are usually spelled out letter by letter, which the audio fills in better."""
    w = str(word).lower()
    latin = lambda t: len(t) >= 3 and t.isascii() and t.isalpha() and any(c in "aeiouy" for c in t)
    if latin(w):
        return simple.read_any(w)
    runs = re.findall(r"[a-z]+|[^a-z]+", w)
    if own is None or len(runs) < 2:
        return None
    out: list[str] = []
    for t in runs:
        out += ((simple.read_any(t) if latin(t) else None) if t.isascii() else own(t)) or []
    return out or None


def spell(words: Sequence[str], language: str) -> list:
    """The sounds of each word from its spelling alone; None for a word the language's reader cannot read.

    Hand-written readers first, then the table readers, then the letter model (English); a code
    none of them knows is read by the any-language reader.
    """
    code = language if language in RULE_LANGUAGES else language.split("-")[0].lower()
    words = [bare(w) for w in words]
    if code in RULE_LANGUAGES:
        own = lambda t: sounds_for([t], language)[0]
        return [s or _foreign_name(w, own) for w, s in zip(words, sounds_for(words, language))]
    if code in simple.LANGUAGES:
        return [simple.read(w, code) or _foreign_name(w, lambda t: simple.read(t, code)) for w in words]
    if code in letters.LANGUAGES():
        return letters.default().read(words, code)
    if code.isalpha() and 2 <= len(code) <= 3:  # a language without a reader of its own
        return [simple.read_any(w) for w in words]
    raise ValueError(f"{language!r} is not a language code; use one from ciada.languages(), any other two- or three-letter code, or pass sounds=")


def read(words: Sequence[str], language: str, log_probs: np.ndarray, spelled: list | None = None) -> list[list[str]]:
    """The sounds of each word, from its spelling (`spelled`, if that was done already); a word no
    reader can read takes the sounds heard in its place."""
    sounds = spell(words, language) if spelled is None else spelled
    if all(s is None for s in sounds):
        raise ValueError(f"none of the words could be read as {language!r}: check the language code, or pass sounds=")
    return fill_unreadable(sounds, log_probs, units, symbol, weights=[max(len(bare(w)), 1) for w in words])


def _prepare(wav: np.ndarray, words: Sequence[str], language: str | None):
    """The mel bands before levelling, and the words read by spelling: what does not wait for the speech model."""
    return speech.raw_mel(wav), None if language is None else spell(words, language)


def align(
    audio,
    text: str | Sequence[str] | None = None,
    language: str | None = None,
    *,
    sounds: Sequence[Sequence[str]] | None = None,
    check: bool = False,
    sample_rate: int | None = None,
) -> Alignment:
    """Find when each word and each sound was said.

    audio: a path, file bytes, an array of samples or (array, rate); see `audio.load_audio`.
    text: the words that were said, as one string or a list of words.
    language: a code from `ciada.languages()`; the words are read into sounds by that language's
        reader. Any other two- or three-letter code is read by the any-language reader.
    sounds: instead of `language`, the sounds of each word yourself, as lists of IPA strings (any
        language; `text` is then only used to label the words).
    check: also look for single words of the text that were never said (one extra pass per word).
        Recordings longer than 30 s are always checked for whole passages that were never said and
        for speech the text does not cover; `check` adds nothing there.
    """
    wav = load_audio(audio, sample_rate)
    duration = len(wav) / SAMPLE_RATE
    if duration < 0.1:
        raise ValueError("the recording is shorter than a tenth of a second")
    words = list(split(text, language) if isinstance(text, str) else text or [])
    if sounds is not None:
        word_sounds = [list(w) for w in sounds]
        if not words:
            words = ["".join(w) for w in word_sounds]
        if len(words) != len(word_sounds) or not all(word_sounds):
            raise ValueError("sounds must hold one non-empty list of IPA strings per word of the text")
    elif not words:
        raise ValueError("no words to align: text is empty")
    elif language is None:
        raise ValueError(f"give language= (one of {', '.join(languages())}) or the sounds of each word as sounds=")

    wav = wav * np.float32(raise_by(wav))
    own = language if sounds is None else None
    if speech.THREADS == 1:
        lp, layers = speech.default()(wav)
        mel, spelled = _prepare(wav, words, own)
    else:  # the speech model leaves cores idle, so the rest is done beside it
        with ThreadPoolExecutor(1) as beside:
            prepared = beside.submit(_prepare, wav, words, own)
            lp, layers = speech.default()(wav)
            mel, spelled = prepared.result()
    mel = speech.level(mel, on=speech.active(mel, lp))
    net = network.default()
    if sounds is None:
        word_sounds = read(words, language, lp, spelled)
    by_ear = sounds is None and _vowels_by_ear(language, words)
    tried = VOWELS_TRIED.get(str(language).split("-")[0].lower(), ("a", "i", "u"))

    if duration <= LONG:
        heard = net.listen(mel, layers, lp)
        if by_ear:
            flat, word = _flat(word_sounds)
            first = search.decode(net.pairs(heard, flat, word), word)
            if first is not None:
                word_sounds = insert_vowels(word_sounds, _spans(word_sounds, first), lp, units, candidates=tried)
        said = np.ones(len(words), bool)
        if check:
            said, path = checks.unsaid(net, heard, lp, word_sounds)
        else:
            flat, word = _flat(word_sounds)
            path = search.decode(net.pairs(heard, flat, word), word)
        if path is None:
            raise ValueError("the recording is too short for this text")
        if path.sure.mean() < search.UNSURE:
            flat, word = _flat([w for w, here in zip(word_sounds, said) if here])
            path = search.with_lengths(net.pairs(heard, flat, word), word, flat, path)
        return Alignment(_build(words, word_sounds, said, path.start, path.end, path.start_spread, path.end_spread), [], duration)

    # a long recording: line it up roughly, then search it piece by piece
    cache: dict = {}

    def listen(f0: int, f1: int):
        if cache.get("rows") != (f0, f1):
            cache["rows"], cache["heard"] = (f0, f1), net.listen(mel[4 * f0 : 4 * f1], layers[f0:f1], lp[f0:f1])
        return cache["heard"]

    def line_up():
        return long.Evidence(lp, [[u for s in w for u in units(s)] for w in word_sounds], unit_table())

    ev = line_up()
    if by_ear:  # add the vowels the script leaves out first: without them the text looks shorter than the speech
        word_sounds = list(word_sounds)
        for f0, f1, ws in long.pieces(ev):
            part = [word_sounds[w] for w in ws]
            flat, word = _flat(part)
            path = search.decode(net.pairs(listen(f0, f1), flat, word), word)
            if path is not None:
                for w, with_vowels in zip(ws, insert_vowels(part, _spans(part, path), lp[f0:f1], units, candidates=tried)):
                    word_sounds[w] = with_vowels
        ev = line_up()

    def score(f0: int, f1: int, part) -> float:
        flat, word = _flat(part)
        z = search.total(net.pairs(listen(f0, f1), flat, word), word)
        if not z > search.NEG / 2:
            raise ValueError("too short")
        return z

    long.refine(ev, word_sounds, score)
    cache.clear()
    cut = long.pieces(ev)

    def place(piece):
        f0, f1, ws = piece
        flat, word = _flat([word_sounds[w] for w in ws])
        heard = net.listen(mel[4 * f0 : 4 * f1], layers[f0:f1], lp[f0:f1])
        return flat, search.decode(net.pairs(heard, flat, word), word)

    # the pieces do not depend on each other, so a few are searched at a time
    with ThreadPoolExecutor(min(speech.AT_ONCE, max(len(cut), 1))) as pool:
        placed = list(pool.map(place, cut))
    start, end, spread_a, spread_b = [], [], [], []
    for (f0, f1, ws), (flat, path) in zip(cut, placed):
        if path is None:  # no room for the words: spread them evenly and give no margins
            edges = np.linspace(f0, f1, len(flat) + 1) * speech.FRAME
            start += list(edges[:-1])
            end += list(edges[1:])
            spread_a += [np.nan] * len(flat)
            spread_b += [np.nan] * len(flat)
            continue
        start += list(path.start + f0 * speech.FRAME)
        end += list(path.end + f0 * speech.FRAME)
        spread_a += list(path.start_spread)
        spread_b += list(path.end_spread)
    uncovered = [(round(a, 2), round(b, 2)) for a, b in ev.uncovered()]
    return Alignment(_build(words, word_sounds, ev.said, start, end, np.array(spread_a), np.array(spread_b)), uncovered, duration)


def _one(item, language, check):
    try:
        audio, text, *own = item
        return align(audio, text, own[0] if own else language, check=check)
    except Exception as e:  # noqa: BLE001  (handed back in place of the result)
        return e


def _worker():
    speech.THREADS = network.THREADS = letters.THREADS = 1  # one core per process: the processes are the parallelism
    speech.AT_ONCE = 1


def align_many(items, language: str | None = None, *, check: bool = False, workers: int | None = None) -> list:
    """Align many recordings at once, each in one of `workers` processes (default: half the cores, at most 8).

    items: (audio, text) pairs, or (audio, text, language) to mix languages. Paths are best as
        audio: arrays are copied to the worker.
    Returns one result per item, in order: an Alignment, or the exception that item raised (a bad
    file does not stop the rest). Each process loads its own copy of the models, about 0.3 GB, and
    a long recording needs its own memory on top (about 2.4 GB for an hour), so keep `workers`
    small for long recordings. Call it under `if __name__ == "__main__":` in a script.
    """
    import multiprocessing
    import os
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    items = list(items)
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    workers = max(1, min(int(workers), len(items)))
    if workers <= 1:
        return [_one(item, language, check) for item in items]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker) as pool:
        return list(pool.map(partial(_one, language=language, check=check), items, chunksize=max(1, len(items) // (workers * 8))))
