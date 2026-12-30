"""`align`: a recording and what was said in, the time of every word and sound out."""

from __future__ import annotations

import copy
import functools
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from typing import NamedTuple, Sequence

import numpy as np

from . import check as checks
from . import extra as extras
from . import formats, letters, long, network, search, speech
from .audio import SAMPLE_RATE, load_audio, raise_by, with_floor
from .codes import known
from .echo import reduce_echo
from .sounds import symbol, unit_table, units
from .text import LANGUAGES as RULE_LANGUAGES
from .text import OTHER_WAYS, arabic_words, fill_unreadable, insert_vowels, numbers, prefer, settle, share_silent, simple, sounds_for, thai
from .text.marks import half_width, with_marks

MOST_SOUNDS = 50  # sounds a second: twice the fastest speech
FAST = 20  # sounds a second: read speech has 8 to 15
TOO_SHORT = "the recording is too short for this text"
AROUND = 50  # rows (1 s) of audio on either side of a piece that the networks also hear
LONG = 30.0  # seconds; a longer recording is lined up roughly first and searched in pieces
MATCHED = 0.3  # share of the text's sounds that the quick read must have before short pieces of extra speech are looked for
PIECES = 2  # of them searched at the same time; more takes memory and is no faster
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
    start_margin, end_margin: how far off the edge may be, in seconds. On recordings
    of ten languages, about three edges in four that people had placed or corrected lay within it.
    """

    text: str
    start: float | None
    end: float | None
    start_margin: float | None = None
    end_margin: float | None = None
    said: bool = True
    sounds: list[Sound] = field(default_factory=list)


@dataclass
class Extra:
    """Speech that the text does not have.

    before: which word of the text it stands before, counted from 0; after the last word it is how many words there are.
    sounds: what it sounded like to the speech model, in IPA. A quick read, rougher than the sounds of the words."""

    start: float
    end: float
    before: int
    sounds: list[str] = field(default_factory=list)


_GAP = 0.015  # seconds between two words that make a pause
_STOPS = tuple("pbtdkɡg")  # sounds that begin with a silent closure


@dataclass
class Alignment:
    """words: every word of the text, in order. uncovered: (start, end) of speech the text does not
    have, reported when whole passages are looked for (see `align`). duration: seconds of audio.
    fit: how well the text and the recording belong together: about 6 for clear speech and its own
        words, under 2.5 for nearly all other words (see `check.fit`). A wrong text of a few words can get more.
    warning: set when the text and the recording do not seem to belong together; the times are then
        a guess, whatever their margins say.
    extra: with `check`, all speech that the text does not have, down to an "um" or a word said twice;
        without it, the passages in `uncovered`."""

    words: list[Word]
    uncovered: list[tuple[float, float]]
    duration: float
    fit: float | None = None
    warning: str | None = None
    extra: list[Extra] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def tightened(self, file_edge: float = 0.1, pause: float = 0.01, start: float | None = None, closure: float = 0.0) -> "Alignment":
        """A copy for corpora that mark words tightly, or cut their files at the first and last word.

        file_edge: a first word that starts this close to the start of the recording starts there, and
            a last word that ends this close to its end ends there. Seconds.
        pause: how far a word's edge beside a pause moves into the word. Seconds, never more than a
            third of the word.
        start: the same for a word's start alone, when it differs from its end. Seconds.
        closure: how much earlier a word starts that begins with p, b, t, d, k or g after a pause. The
            lips or the tongue close without a sound before such a word is heard; some corpora, Buckeye
            among them, count that as part of the word and others, TIMIT among them, do not. Seconds."""
        new = copy.deepcopy(self)
        said = [w for w in new.words if w.said]
        old = [(w.start, w.end) for w in said]
        others = [(x.start, x.end) for x in self.extra] + list(self.uncovered)
        for i, (w, (a, b)) in enumerate(zip(said, old)):
            most, into = min(pause, (b - a) / 3), min(pause if start is None else start, (b - a) / 3)
            before = max([old[i - 1][1] if i else 0.0] + [x for _, x in others if x <= a + _GAP])  # the end of what was said before it, in the text or not
            if i == 0 or a - before > _GAP:
                if closure and w.sounds and w.sounds[0].ipa[:1] in _STOPS:
                    into = -min(closure, a - before)
                w.start = 0.0 if i == 0 and a < file_edge and not before else round(a + into, 4)
            if i == len(said) - 1 or old[i + 1][0] - b > _GAP:
                w.end = round(self.duration, 4) if i == len(said) - 1 and self.duration - b < file_edge else round(b - most, 4)
            for s in w.sounds:
                s.start, s.end = min(max(s.start, w.start), w.end), max(min(s.end, w.end), w.start)
            if w.sounds:
                w.sounds[0].start, w.sounds[-1].end = w.start, w.end
        return new

    def to_srt(self) -> str:
        """Subtitles, cut at the ends of sentences and at pauses."""
        return formats.srt(self)

    def to_vtt(self) -> str:
        """WebVTT subtitles with a time before every word."""
        return formats.vtt(self)

    def save(self, path) -> None:
        """Write a file, its kind read from the name: .srt, .vtt, .TextGrid (Praat), .txt (Audacity labels), .csv or .json."""
        formats.save(self, path)

    def to_textgrid(self) -> str:
        """The alignment as a Praat TextGrid with a "words" and a "sounds" tier. Words that were not said are left out.
        Speech that the text does not have, when any was found, gets an "extra" tier."""

        def tier(name: str, marks: list[tuple[float, float, str]]) -> list[str]:
            rows, at = [], 0.0
            for i, (a, b, label) in enumerate(marks):  # Praat wants the whole time line covered, so pauses become empty intervals
                a = max(min(a, self.duration - 0.001 * (len(marks) - i)), at)
                b = min(max(b, a + 0.001), self.duration - 0.001 * (len(marks) - i - 1))  # an interval cannot be empty; a sound squeezed to nothing still shows
                if a > at + 0.005:
                    rows.append((at, a, ""))
                else:  # no pause worth an interval of its own
                    a = at
                rows.append((a, b, label))
                at = b
            if round(self.duration, 4) > round(at, 4):  # as written below: an interval cannot be empty
                rows.append((at, self.duration, ""))
            out = ['        class = "IntervalTier"', f'        name = "{name}"', "        xmin = 0", f"        xmax = {self.duration:.4f}",
                   f"        intervals: size = {len(rows)}"]  # fmt: skip
            for i, (a, b, label) in enumerate(rows, 1):
                text = label.replace('"', '""')
                out += [f"        intervals [{i}]:", f"            xmin = {a:.4f}", f"            xmax = {b:.4f}", f'            text = "{text}"']
            return out

        said = [w for w in self.words if w.said]
        tiers = [tier("words", [(w.start, w.end, w.text) for w in said]), tier("sounds", [(s.start, s.end, s.ipa) for w in said for s in w.sounds])]
        if self.extra:
            tiers.append(tier("extra", [(x.start, x.end, " ".join(x.sounds)) for x in self.extra]))
        head = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {self.duration:.4f}", "tiers? <exists>", f"size = {len(tiers)}", "item []:"]
        for i, t in enumerate(tiers, 1):
            head += [f"    item [{i}]:"] + t
        return "\n".join(head) + "\n"


# what ends a word although no space is written: a zero-width space, a long dash, dots of omission
_TAGS = re.compile(r"</?(?:i|b|u|s|em|strong|ruby|rt)>|</?(?:font|span|c|v)(?:[ .][^<>]*)?>|\{\\[^{}]*\}", re.IGNORECASE)  # how subtitles mark letters: <i>, {\an8}
_BREAKS = re.compile("[\u200b\ufeff]|(?<=\\w)(?:[\u2014\u2015\u2026]|\\.{3,}|--+)(?=\\w)")
# letters in another dress: full- and half-width forms, mathematical alphabets, joined letters, Arabic letters by position
_DRESSED = re.compile("[\ufb00-\ufb06\ufb1d-\ufdff\ufe70-\ufefc\uff01-\uff9f\U0001d400-\U0001d7ff]+")
_UNSEEN = re.compile("[\u00ad\u200e\u200f\u202a-\u202e\u2060\u2066-\u2069\ufe00-\ufe0f]")  # soft hyphens and writing-direction marks


_ACCENT = re.compile("(?<=\\w)[\u00b4`\u2032](?=\\w)")  # what a keyboard without an apostrophe offers: L´été


def plain(word: str) -> str:
    """The word in ordinary letters, without marks that are not seen."""
    word = unicodedata.normalize("NFC", word)  # file names on a Mac hold letters taken apart: 한 as ㅎ, ㅏ, ㄴ
    word = _ACCENT.sub("'", word.replace("\u2011", "-"))
    return _DRESSED.sub(lambda m: unicodedata.normalize("NFKC", m[0]), _UNSEEN.sub("", word))


def split(text: str, language: str | None = None) -> list[str]:
    """Words of a sentence: split at spaces, tokens without a letter or digit dropped, but for a sign that is said ("50 %", "Marks & Spencer").

    Chinese is written without spaces, so there every character is a word, and so is a number or a
    run of Latin letters. Japanese is cut into words by pyopenjtalk unless it already is, and Thai
    by pythainlp (`pip install "ciada[th]"`); to cut Thai yourself, give its words as a list.
    """
    text = _BREAKS.sub(" ", _TAGS.sub("", text))
    lettered = lambda t: any(unicodedata.category(c)[0] in "LN" or c in "۽۾" for c in t)  # the two Sindhi signs are words
    code = known(language) if language else ""
    runs = re.findall(r"[\u3040-\u30ff\u3400-\u9fff]+", text) if code == "ja" else []
    # not cut into words by whoever wrote it: no space at all in what is more than one word in kana, or a long run
    if len(text.split()) == 1 and any(c > "\u3400" for r in runs for c in r) or max(map(len, runs), default=0) > 8:
        from .text.reader import japanese_words

        return japanese_words(text)
    if code == "ja":
        text = re.sub(r"(?<=[、。！？])(?=\S)", " ", text)
    tokens = text.split()
    digit = lambda i: 0 <= i < len(tokens) and any(c.isdigit() for c in tokens[i])
    said = lambda i, t: bool(code) and (t == "&" or (t.strip("(),.;:\"”“»«") in tuple("%°$€£¥₹₩₽₺№") and (digit(i - 1) or digit(i + 1)) or t == "+" and digit(i - 1) and digit(i + 1)))
    tokens = [t for i, t in enumerate(tokens) if lettered(t) or said(i, t)]
    if code in ("zh", "yue"):
        phone, pair = r"(?<!\d)0\d{1,3}-\d{3,4}(?:-\d{4})?(?!\d)", r"(?<![/~\d-])\d+(?:[.,]\d+)?[/~-]\d+(?:[.,]\d+)?(?![/~-]?\d)"  # 3-5天, 1/2; a date stays three numbers
        number = rf"{phone}|(?:{pair}|[$€£¥￥]?(?:(?<![\w.])[-−])?\d+(?:[.,:]\d+)*)" + r"(?:\s?[%％°℃℉]C?|[A-Za-z]+(?:/[A-Za-z]+)?²?)?"
        whole = [half_width(t) for t in tokens]
        tokens = [w for t in whole for w in with_marks([c for c in re.findall(number + r"|[A-Za-zÀ-ÖØ-öø-ɏ][A-Za-zÀ-ÖØ-öø-ɏ0-9]*|\w", t) if lettered(c)], t)]
    if code == "th":
        tokens = [thai.whole_am(t) for t in tokens]  # its dictionary knows no other spelling
        try:
            from pythainlp.tokenize import word_tokenize
        except ImportError:
            raise ImportError('Thai is written without spaces: install pythainlp (pip install "ciada[th]") or give the words as a list') from None
        cut = [w for t in tokens for w in word_tokenize(t, engine="newmm", keep_whitespace=False)]
        tokens = [w for i, w in enumerate(cut) if lettered(w) or w == "%" and i and cut[i - 1][-1:].isdigit()]
    return tokens


def words_of(text, language: str | None) -> list[str]:
    """The words of a string (`split`), or the items of a list as strings."""
    if text is None:
        return []
    if isinstance(text, str):
        return split(text, language)
    if isinstance(text, (bytes, bytearray, dict)) or not hasattr(text, "__iter__"):
        raise ValueError(f"text must be a string or a list of words, got {type(text).__name__}")
    words = list(text)
    for k, w in enumerate(words):
        if w is None or not str(w).strip():
            raise ValueError(f"word {k} of the text is empty")
    return [" ".join(str(w).split()) for w in words]  # a line read from a file still has its line break


def given(sounds, words: list[str]) -> tuple[list[str], list[list[str]]]:
    """The words and their sounds when the caller gives the sounds."""
    shape = "sounds must hold one non-empty list of IPA strings per word, such as [['h', 'ə'], ['l', 'oʊ']]"
    if isinstance(sounds, str) or not hasattr(sounds, "__iter__"):
        raise ValueError(shape)
    word_sounds = list(sounds)
    if any(isinstance(w, str) or not hasattr(w, "__iter__") for w in word_sounds):  # a string would fall apart into its characters
        raise ValueError(shape)
    word_sounds = [list(w) for w in word_sounds]
    if not words:
        words = ["".join(map(str, w)) for w in word_sounds]
    if len(words) != len(word_sounds) or not word_sounds or not all(word_sounds) or not all(isinstance(s, str) for w in word_sounds for s in w):
        raise ValueError(shape)
    for text, w in zip(words, word_sounds):
        if not any(units(s) for s in w):
            raise ValueError(f"no IPA symbol in the sounds of {text!r}: {w}. Sounds must be IPA, such as ['h', 'ə', 'l', 'oʊ'], not ARPABET or X-SAMPA")
    return words, word_sounds


def _monotone(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    start = np.maximum.accumulate(start)
    end = end.copy()
    end[:-1] = np.minimum(end[:-1], start[1:])
    return start, np.maximum(end, start)


def _build(words: Sequence[str], found: _Found, seconds: float) -> list[Word]:
    if not len(found.start):
        return [Word(text, None, None, said=False) for text in words]
    start, end = _monotone(np.minimum(found.start, seconds), np.minimum(found.end, seconds))  # the last 5 ms step may reach past the audio
    out, k = [], 0
    for text, sounds, said in zip(words, found.word_sounds, found.said):
        if not said:
            out.append(Word(text, None, None, said=False))
            continue
        last = k + len(sounds) - 1
        margins = (None, None)
        if np.isfinite(found.start_spread[k]):
            margins = checks.ranges(found.start_spread[k])[2], checks.ranges(found.end_spread[last])[2]
        marks = [Sound(s, round(float(a), 4), round(float(b), 4)) for s, a, b in zip(sounds, start[k:], end[k:])]
        out.append(Word(text, marks[0].start, marks[-1].end, *margins, True, marks))
        k = last + 1
    return out


def languages() -> tuple[str, ...]:
    """Languages with a reader of their own. Text in any other language is read letter by letter
    at the commonest value of each letter (see `ciada.text.simple.read_any`), or pass `sounds=`."""
    return tuple(sorted((set(RULE_LANGUAGES) | set(simple.LANGUAGES) | set(letters.languages())) - {"*"}))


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
    """The languages of VOWELS_BY_EAR always; one without a reader of its own when its text is in Arabic or Hebrew script."""
    if language in VOWELS_BY_EAR:
        return True
    if language in RULE_LANGUAGES or language in simple.LANGUAGES or language in letters.languages():
        return False
    text = [c for w in words for c in str(w) if c.isalpha()]
    abjad = sum(0x0590 <= ord(c) <= 0x08FF or 0xFB1D <= ord(c) <= 0xFEFC for c in text)
    return abjad > len(text) / 2


def _english(word: str) -> list[str] | None:
    return letters.default().read([word], "en")[0]


def _initials(word: str) -> list[str] | None:
    """The names of the letters in English: MRI, IOC."""
    ways = numbers.readings([word], "en") if word.isascii() and word.isupper() and 1 < len(word) < 6 else {}
    return _in_sounds(ways[0][0][0], {}) if ways and len(ways[0]) == 1 else None


_ALIKE = str.maketrans("aceiopxykhmtb", "асеіорхукнмтв")  # Latin letters that a Cyrillic text holds by mistake


def _letter_name(letter: str, language: str, own) -> list[str] | None:
    """A Latin letter that stands alone. Its name is another one in every language that writes with these letters, so there it is left
    to the recording; the others say the English one: the G of G7."""
    if _reads_latin(language):
        return None
    if language in ("ru", "uk", "be", "bg", "mk", "sr", "kk", "ky", "tg", "mn"):
        return own(letter.translate(_ALIKE)) if letter.translate(_ALIKE) != letter else None
    names = numbers._spelled(letter, "en")
    return _in_sounds(names[0], {}) if names else None


def _read_any(word: str) -> list[str] | None:
    """A word that the reader of the text cannot read. Without uroman one in another script takes the sounds heard in its place."""
    try:
        return simple.read_any(word)
    except ImportError:
        return None


def _latin(word: str) -> bool:
    return len(word) >= 3 and word.isascii() and word.isalpha() and any(c in "aeiouy" for c in word.lower())


def _foreign_ways(word: str) -> list[list[str]]:
    """A word in Latin letters inside a text in another script: by its letters' commonest values, or the English way."""
    return [w for w in (simple.read_any(word.lower()), _english(word)) if w]


def _foreign_name(word: str, own, language: str) -> list[str] | None:
    """A word the language's reader could not read because it is in Latin letters, most often a name: the
    first of its `_foreign_ways`. A word that mixes the two (a Latin name with an ending in
    the language's own script) is read piece by piece, `own` reading the pieces in its script.
    Short all-consonant runs are left alone: they are usually spelled out letter by letter, which the audio fills in better."""
    w = str(word).lower()
    lettered = lambda c: unicodedata.name(c, "").startswith(("LATIN", "GREEK", "CYRILLIC"))  # in other scripts the marks are no accents: バ is not ハ
    if len(w) == 1 and w.isascii() and w.isalpha():
        return _letter_name(w, language, own)
    unaccented = "".join({"ł": "l", "ø": "o", "đ": "d", "ß": "ss", "æ": "ae", "œ": "oe"}.get(c, unicodedata.normalize("NFD", c)[0] if lettered(c) else c) for c in w)
    if unaccented != w and own(unaccented):
        return own(unaccented)  # a foreign accent on letters the reader knows
    if _initials(word):
        return _initials(word)
    if _latin(unaccented):
        return _foreign_ways(unaccented)[0]
    runs = re.findall(r"[a-zA-Z]+|[^a-zA-Z]+", str(word))
    if len(runs) < 2:
        return None
    out: list[str] = []
    for t in runs:
        if t.isascii():
            piece = _initials(t) or (_foreign_ways(t)[0] if _latin(t) else None) or (_letter_name(t, language, own) if t.isupper() and len(t) == 1 else None)
        else:
            piece = own(t.lower())
        if not piece:
            return None  # half a word would be worse than none: the recording fills it in
        out += piece
    return out


_SAID = re.compile(r"/[^/]+/|[^\s/]+")  # a way of saying something: words, and sounds between slashes


def _in_sounds(way: str, sounds: dict[str, list[str]]) -> list[str] | None:
    """A way of saying something, in words and /sounds/, as sounds; None when a word of it could not be read."""
    out: list[str] = []
    for t in _SAID.findall(way):
        if t[0] == "/":
            out += t[1:-1].split(".")
        elif sounds.get(t):
            out += sounds[t]
        else:
            return None
    return out


def ways_to_say(words: Sequence[str], language: str) -> dict[int, list[list[list[str]]]]:
    """Numbers, signs, initials and short forms among the words: index -> its parts, each a list of ways, each a list of sounds."""
    parts = numbers.readings(words, language)
    if not parts:
        return {}
    said = sorted({t for p in parts.values() for ways in p for w in ways for t in _SAID.findall(w) if t[0] != "/"})
    if language in ("zh", "yue"):  # read in context, so one at a time
        sounds = {t: _spell([t], language)[0] for t in said}
    else:
        sounds = dict(zip(said, _spell(said, language)))
    out = {}
    for k, p in parts.items():
        found = []
        for ways in p:
            readable = {}  # by its sounds: the words first written that way. The same words again are there to keep the others behind
            unique = [s for w in ways if (s := _in_sounds(w, sounds)) is not None and readable.setdefault(tuple(s), w) == w]
            if unique:
                found.append(unique)
        if any(s for ways in found for s in ways) or not any(w for ways in p for w in ways):
            out[k] = found or [[[]]]
    return out


def spell(words: Sequence[str], language: str) -> list:
    """The sounds of each word from its spelling alone; None for a word that cannot be read. A number or
    short form that can be said in several ways gets the likeliest (`ways_to_say` has them all)."""
    return _open(words, language)[0]


def _reads_latin(code: str) -> bool:
    """Is the language one written in Latin letters?"""
    if code in RULE_LANGUAGES:
        return bool(sounds_for(["mata"], code)[0])
    return code not in simple.LANGUAGES or bool(simple.read("mata", code))


def _open(words: Sequence[str], language: str) -> tuple[list, dict]:
    """The sounds of every word, None for one that cannot be read, and the ways to say those that have several:
    word -> its parts, each a list of ways. An item of several words ("Nueva York", a line of subtitles) is read word by word."""
    language = known(language)
    inside = [_TAGS.sub("", str(w)).split() or [""] for w in words]
    if any(len(p) > 1 for p in inside):
        flat, flat_ways = _open([w for p in inside for w in p], language)
        sounds, ways, k = [], {}, 0
        for n, p in enumerate(inside):
            of = range(k, k + len(p))
            k += len(p)
            sounds.append(None if any(flat[i] is None for i in of) else [s for i in of for s in flat[i]])
            if sounds[-1] is not None and any(i in flat_ways for i in of):
                ways[n] = [part for i in of for part in flat_ways.get(i, [[flat[i]]])]
        return sounds, ways
    words = _apostrophes([plain(p[0]) for p in inside], language)
    ways = ways_to_say(words, language)
    sounds = _spell(words, language)
    for k, parts in ways.items():
        sounds[k] = [s for p in parts for s in p[0]]
    if language in RULE_LANGUAGES:
        for k, w in enumerate(words):
            gloss = _GLOSS.search(w) if k not in ways else None
            if gloss and sounds[k] and (short := _spell([gloss[1] + gloss[3]], language)[0]):
                ways[k] = [[short, sounds[k]]]
                sounds[k] = short
    if any(_latin(bare(w)) for w in words) and not _reads_latin(language):
        for k, w in enumerate(words):
            if k not in ways and _latin(bare(w)) and sounds[k] == (both := _foreign_ways(bare(w)))[0]:
                ways[k] = [both]
    if language in ("tr", "az"):  # the I of IRAK is an ı, that of FIFA an i
        loud = numbers._in_capitals(words)
        for k, w in enumerate(words):
            other = w.replace("I", "İ")  # Instagram, İstanbul typed with an I
            if k not in ways and other != w and sounds[k] and (dotted := _spell([other], language)[0]) and dotted != sounds[k]:
                ways[k] = [[sounds[k]] * (numbers._RATHER if k in loud else 1) + [dotted]]
    return share_silent(sounds, ways), ways


_INNER = re.compile(r"(?<=[\w'’])[\"“”„«»()\[\]<>《》〈〉「」『』·,]+(?=\w)|(?<=[^\W\d_a-zA-Z])['‘’]+(?=[가-힣])")  # marks inside a word: “영향”을, 서울·부산
_GLOSS = re.compile(r"(\w+)[(（]([^()（）]+)[)）](\w*)")  # 깁슨(Gibson)은: the part in brackets may be left unsaid
_PARTS = re.compile(r"(?:[/\\+&]|(?<=\w)[-\u2010-\u2015_\u2026](?=\w)|(?<=\w)\.(?=[^\W\d])|(?<=[^\W\d])\.(?=\w))+")  # 2.5 stays whole


_CAPITALS = re.compile(r"[^\W\da-zıİğşçöü_]{2,}(?![^\W\dA-Z_])")  # initials, and the initials of FIFA'nın
_MARK = re.compile("(?<=\\w)[\u2019\u2018\u02bc\u02bb](?=\\w)")
_JOINT = re.compile("(?<=[\u0600-\u06ff])\u200c")  # می‌خواهم
_TONED = re.compile(r"(?:[^\W\d]+\d{1,2})+[^\W\d]*")


def _apostrophes(words: Sequence[str], language: str) -> list[str]:
    """With the one apostrophe that every reader knows, whichever was typed, and without the joints that only shape Arabic letters."""
    return [_JOINT.sub("", _MARK.sub("'", w)) for w in words]


def _spell(words: Sequence[str], language: str) -> list:
    """`_spell_whole`, with a compound written with a slash or a dash ("and/or", "x-ray") read part by part."""
    words = [bare(numbers.NOTE.sub("", w)) for w in _apostrophes(words, language)]
    if language in RULE_LANGUAGES:
        words = [_INNER.sub("", w) for w in words]
    at = re.compile(r"[/\\]") if language in ("fr", "ru") else _PARTS  # these two readers know their dashes
    parts = [[p for p in at.split(w) if any(c.isalnum() for c in p)] or [w] for w in words]
    if all(len(p) == 1 for p in parts):
        return _spell_whole(words, language)
    whole = _spell_whole([p[0] if len(p) == 1 else w for w, p in zip(words, parts)], language)
    for k, p in enumerate(parts):
        if len(p) > 1:
            pieces = _spell_whole(p, language)
            if all(pieces) and not (language == "ja" and whole[k]):  # the dictionary knows Wi-Fi
                whole[k] = [s for w in pieces for s in w]
    return whole


def _spell_whole(words: Sequence[str], language: str) -> list:
    """Every word by the language's reader: hand-written readers first, then the table readers, then the
    letter model (English); a code none of them knows is read by the any-language reader."""
    if language in RULE_LANGUAGES:
        own = lambda t: sounds_for([t], language)[0]
        return [s or _foreign_name(w, own, language) for w, s in zip(words, sounds_for(words, language))]
    if language in simple.LANGUAGES:
        return [simple.read(w, language) or _foreign_name(w, lambda t: simple.read(t, language), language) for w in words]
    if language in letters.languages():
        return [s or _read_any(w) for w, s in zip(words, letters.default().read(words, language))]
    lettered = [w for w in words if any(c.isalpha() for c in w)]
    if 2 * sum(bool(_TONED.fullmatch(w)) for w in lettered) > len(lettered) > 1:  # spellings with a number for the tone: nda3 yo2o
        words = [re.sub(r"\d", "", w) if _TONED.fullmatch(w) else w for w in words]
    return [simple.read_any(w) for w in words]


def read(words: Sequence[str], language: str, log_probs: np.ndarray, spelled: tuple | None = None) -> list[list[str]]:
    """The sounds of each word, from its spelling (`spelled`, if that was done already); where a number or
    short form can be said in several ways the recording picks, a word no reader can read takes the sounds
    heard in its place, and a word is read another way (`OTHER_WAYS`) where the recording clearly has it."""
    sounds, ways = _open(words, language) if spelled is None else spelled
    sounds = settle(sounds, ways, log_probs, units)
    if all(s is None for s in sounds) and any(c.isalpha() for w in words if not simple.counts(w) for c in w):
        raise ValueError(f"none of the words could be read as {language!r}: check the language code, or pass sounds=")
    sounds = fill_unreadable(sounds, log_probs, units, symbol, weights=[max(len(bare(w)), 1) for w in words])
    find = OTHER_WAYS.get(known(language))
    if find:
        others = {k: w for k, w in find([bare(plain(w)) for w in words], sounds).items() if k not in ways}
        sounds = prefer(sounds, others, log_probs, units)
    return sounds


def _at_once() -> int:
    """How many things one alignment does side by side: one in a process of `align_many`, where the processes are the parallelism."""
    return 1 if speech.THREADS == 1 else 4


def _prepare(wav: np.ndarray, words: Sequence[str], language: str | None):
    """The mel bands before leveling, and the words read by spelling: what does not wait for the speech model."""
    return speech.raw_mel(wav), None if language is None else _open(words, language)


def _add_vowels(words: Sequence[str], word_sounds, language: str, log_probs: np.ndarray, score) -> list[list[str]]:
    """The sounds of the words with the short vowels their script leaves out, as they are heard.
    `score(sounds, word)`: the networks' scores of a text on this audio."""
    if language == "ar":
        return arabic_words.by_ear([bare(plain(w)) for w in words], word_sounds, log_probs, units)
    sounds, word = search.flat(word_sounds)
    path = search.decode(score(sounds, word), word)
    if path is None:
        return word_sounds
    return insert_vowels(word_sounds, _spans(word_sounds, path), log_probs, units, candidates=VOWELS_TRIED.get(language, ("a", "i", "u")))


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
    check: also look for single words of the text that were never said, and for speech that the text
        does not have, such as "um" or a word said twice (`extra` in the result). Takes a little under twice as long.
        Whole passages of either kind are always looked for.
    sample_rate: the rate of a bare array of samples (16 kHz when not given).
    """
    wav = load_audio(audio, sample_rate)
    duration = len(wav) / SAMPLE_RATE
    if duration < 0.1:
        raise ValueError("the recording is shorter than a tenth of a second")
    language = known(language) if language is not None else None
    words = words_of(text, language)
    if sounds is not None:
        words, word_sounds = given(sounds, words)
        language = None
    elif not words:
        raise ValueError("no words to align: text is empty")
    elif language is None:
        raise ValueError(f"give language= (one of {', '.join(languages())}) or the sounds of each word as sounds=")
    if float(wav.min()) == float(wav.max()):
        raise ValueError("the recording is silent: every sample is the same")
    marks = _only_marks(words, language) if language is not None and not isinstance(text, str) else []
    if words and len(marks) == len(words):
        raise ValueError("no words to align: the text is only punctuation")
    if marks:
        rest = [w for k, w in enumerate(words) if k not in set(marks)]
        return _with_marks(align((wav, SAMPLE_RATE), rest, language, check=check), words, marks)

    gain = raise_by(wav)
    if gain != 1.0:
        wav = wav * np.float32(gain)  # not in place: the array may be the caller's
    wav = with_floor(reduce_echo(wav))
    if _at_once() == 1:
        lp, layers = speech.default()(wav)
        mel, spelled = _prepare(wav, words, language)
    else:  # the speech model leaves cores idle, so the rest is done beside it
        with ThreadPoolExecutor(1) as beside:
            prepared = beside.submit(_prepare, wav, words, language)
            lp, layers = speech.default()(wav)
            mel, spelled = prepared.result()
    a, b = _speech_only(lp, len(wav), mel)
    if b - a < len(wav):
        sounds = word_sounds if language is None else read(words, language, lp, spelled)
        if sum(len(w) for w in sounds) > (b - a) / SAMPLE_RATE * FAST:
            a, b = 0, len(wav)  # in much noise the speech model may hear one word of twenty: the rest is there all the same
    if b - a < len(wav):
        wav = wav[a:b]
        del lp, layers, mel
        lp, layers = speech.default()(wav)
        mel = speech.raw_mel(wav)
    seconds = len(wav) / SAMPLE_RATE  # without the silence taken off the ends
    del wav  # the networks have what they need, and an hour of samples is 230 MB
    quiet = _silences(lp, mel)
    mel = speech.level(mel, on=speech.active(mel, lp))
    if language is not None:
        word_sounds = read(words, language, lp, spelled)

    vowels = language if language is not None and _vowels_by_ear(language, words) else None
    if duration <= LONG:
        if sum(len(w) for w in word_sounds) > seconds * MOST_SOUNDS:
            raise ValueError(TOO_SHORT)
        found = _align_short(words, word_sounds, vowels, mel, layers, lp, check, quiet)
    else:
        found = _align_long(words, word_sounds, vowels, mel, layers, lp, check, quiet)
    return _finished(_build(words, found, seconds), found.uncovered, duration, a / SAMPLE_RATE, found.total, lp, found.extra)


def _only_marks(words: Sequence[str], language: str) -> list[int]:
    """The items of a list that are punctuation and nothing else, as other tools cut sentences: ["hello", ",", "world"]."""
    marks = [k for k, w in enumerate(words) if not any(unicodedata.category(c)[0] in "LN" or c in "۽۾" for c in w)]
    signs = numbers.readings(words, language) if marks else {}  # a sign that is said: ["50", "%"]
    if marks and language not in numbers.LANGUAGES:
        signs = [k for k in marks if any(c in numbers.SPOKEN for c in words[k])]
    return [k for k in marks if k not in signs]


def _with_marks(found: Alignment, words: Sequence[str], marks: Sequence[int]) -> Alignment:
    """The result with those items put back: they take no time and are not said."""
    left, off = iter(found.words), set(marks)
    place = [k for k in range(len(words)) if k not in off] + [len(words)]
    found.words = [Word(w, None, None, said=False) if k in off else next(left) for k, w in enumerate(words)]
    found.extra = [replace(x, before=place[x.before]) for x in found.extra]
    return found


class _Found(NamedTuple):
    """What the search makes of a recording. start, end and the spreads: one value per sound of the words that were said."""

    word_sounds: Sequence[Sequence[str]]
    said: np.ndarray  # one bool per word
    start: np.ndarray  # seconds, from where the speech begins
    end: np.ndarray
    start_spread: np.ndarray
    end_spread: np.ndarray
    total: float
    uncovered: Sequence[tuple[float, float]] = ()  # passages that the text does not have
    extra: Sequence[Extra] = ()


def _align_short(words, word_sounds, vowels: str | None, mel, layers, lp, check: bool, quiet) -> _Found:
    """One search over the whole recording."""
    net = network.default()
    heard = net.listen(mel, layers, lp)
    score = _scorer(net, heard)
    if vowels:
        word_sounds = _add_vowels(words, word_sounds, vowels, lp, score)
    ev = _line_up(lp, word_sounds)
    if ev.blocks or ev.extra:  # whole passages that only the text or only the recording has
        found = _align_long(words, word_sounds, None, mel, layers, lp, check, quiet, heard, ev)
        if found is not None:
            return found
    said, path = np.ones(len(words), bool), None
    if check:
        said, path = checks.unsaid(score, word_sounds)
        if path is None:
            raise ValueError(TOO_SHORT)
    spoken = [w for w, here in zip(word_sounds, said) if here]
    path, total = _search(score, spoken, path)
    if path is None:
        raise ValueError(TOO_SHORT)
    more: list[Extra] = []
    if check and checks.fit(total, sum(map(len, spoken)), lp) >= POOR_FIT:
        path, more = _with_extra(score, heard, lp, spoken, path)
        _count_all(more, said)
    return _Found(word_sounds, said, path.start, path.end, path.start_spread, path.end_spread, total, (), more)


def _scorer(net: network.Network, heard: network.Heard):
    """-> score(sounds, word, part=None): the networks' scores of a text on this audio, or on a part of its steps. The last text on
    the whole audio is kept, because the checks and the search ask for the same one."""
    whole = functools.lru_cache(maxsize=1)(lambda sounds, word: net.pairs(heard, sounds, word))

    def score(sounds, word, part: slice | None = None) -> network.Scores:
        if part is None:
            return whole(tuple(sounds), tuple(word))
        return net.pairs(heard.part(part.start, part.stop), sounds, word)

    return score


def _search(score, word_sounds, path: search.Path | None = None, lengths: bool = True) -> tuple[search.Path | None, float]:
    """-> (the path over the sounds of these words, how well they fit). path: what the first search found, when that is known.
    lengths: let the usual lengths of sounds help where the search is unsure."""
    sounds, word = search.flat(word_sounds)
    scores = search.weighed(score(sounds, word), word)  # it is searched twice or more
    path = path or search.decode(scores, word)
    if path is None:
        return None, 0.0
    total = search.spoken(scores, path)
    path, scores = search.let_go(scores, word, path)
    if lengths and path.sure.mean() < search.UNSURE:
        path = search.with_lengths(scores, word, sounds, path)
    return path, total


def _with_extra(score, heard: network.Heard, lp, word_sounds, path: search.Path, spans=(), lengths: bool = True) -> tuple[search.Path, list[Extra]]:
    """Speech that these words do not have, and the path over their own sounds once it has been given its place.
    spans: where the pause is free, in seconds."""
    texts, put_in = list(word_sounds), [False] * len(word_sounds)
    first, last = _ends(texts)
    for _ in range(extras.ROUNDS):
        found = extras.find(score, heard, lp, texts, path.start[first], path.end[last], put_in)
        if not found:
            break
        more, mark = list(texts), list(put_in)
        for x in reversed(found):
            more.insert(x.place, x.sounds)
            mark.insert(x.place, True)
        new, _ = _search(lambda s, w: search.without(score(s, w), spans), more, lengths=lengths)
        if new is None:
            break
        texts, put_in, path = more, mark, new
        first, last = _ends(texts)
    own = np.repeat(~np.array(put_in), [len(w) for w in texts])
    out = [
        Extra(float(path.start[first[i]]), float(path.end[last[i]]), int(i) - sum(put_in[:i]), list(texts[i]))
        for i in np.flatnonzero(put_in)
        if path.end[last[i]] - path.start[first[i]] >= extras.SHORTEST
    ]
    return path._replace(**{name: getattr(path, name)[own] for name in search.Path._fields if name != "total"}), out


def _ends(word_sounds) -> tuple[np.ndarray, np.ndarray]:
    """The place of the first and of the last sound of every word among all sounds."""
    ends = np.cumsum([0] + [len(w) for w in word_sounds])
    return ends[:-1], ends[1:] - 1


def _count_all(more: list[Extra], said: np.ndarray) -> None:
    """`before` counts the words that were said; make it count all words of the text."""
    here = np.append(np.flatnonzero(said), len(said))
    for x in more:
        x.before = int(here[x.before])


def _line_up(lp: np.ndarray, word_sounds) -> long.Evidence:
    return long.Evidence(lp, [[u for s in w for u in units(s)] for w in word_sounds], unit_table())


def _align_long(words, word_sounds, vowels: str | None, mel, layers, lp, check: bool, quiet, whole: network.Heard | None = None, ev: long.Evidence | None = None) -> _Found | None:
    """The text lined up with the whole recording roughly, then searched piece by piece (see `long`).
    whole, ev: what the networks hear in all of it, and the rough line-up with these sounds, when they are known."""
    net = network.default()

    def hear(f0: int, f1: int) -> network.Heard:
        """What the networks hear from row f0 to row f1 (the last row: to the end of the audio), with what lies around it."""
        a, b = max(0, f0 - AROUND), min(len(lp), f1 + AROUND)
        if whole is not None and a == 0 and b == len(lp):
            heard = whole
        else:
            heard = net.listen(mel[speech.ROW_STEPS * a : None if b == len(lp) else speech.ROW_STEPS * b], layers[a:b], lp[a:b])
        return heard.part(speech.ROW_STEPS * (f0 - a), None if f1 >= len(lp) else speech.ROW_STEPS * (f1 - a))

    heard_last = functools.lru_cache(maxsize=1)(hear)  # many texts are tried on one stretch in a row

    pairs_last = functools.lru_cache(maxsize=1)(lambda f0, f1, sounds, word: net.pairs(heard_last(f0, f1), sounds, word))  # one text is tried with many stretches shut

    def fit(f0: int, f1: int, part, over: Sequence[tuple[int, int]] = (), shut: Sequence[tuple[int, int]] = ()) -> float | None:
        """How well these words fit that stretch; None when they do not fit in (see `long.refine`)."""
        sounds, word = search.flat(part)
        if not sounds:
            return None
        at = f0 * speech.FRAME
        scores = pairs_last(f0, f1, tuple(sounds), tuple(word))
        seconds = lambda rows: [((a - f0) * speech.FRAME, (b - f0) * speech.FRAME) for a, b in rows]
        scores = search.without(search.free(scores, seconds(over)) if over else scores, seconds(shut))
        total = search.total(search.shortened(scores, [(a - at, b - at) for a, b in quiet]), word)
        return total if total > search.NEG / 2 else None

    ev = ev or _line_up(lp, word_sounds)
    if vowels:  # these first: without them the text looks shorter than the speech
        word_sounds = list(word_sounds)
        for f0, f1, ws in long.pieces(ev):
            score = lambda s, w: net.pairs(heard_last(f0, f1), s, w)
            for w, full in zip(ws, _add_vowels([words[w] for w in ws], [word_sounds[w] for w in ws], vowels, lp[f0:f1], score)):
                word_sounds[w] = full
        ev = _line_up(lp, word_sounds)
    long.refine(ev, word_sounds, fit, at_once=_at_once())
    if sum(len(w) for w, here in zip(word_sounds, ev.said) if here) > len(lp) * speech.FRAME * MOST_SOUNDS:
        raise ValueError(TOO_SHORT)
    heard_last.cache_clear()
    pairs_last.cache_clear()
    if whole is not None and not ev.extra and ev.said.all():
        return None  # nothing was left out after all: the caller searches it in one piece

    def place(piece) -> tuple[search.Path, list[Extra], list[int]]:
        """The path over the sounds of a piece and speech that it does not have, in seconds from the start of the recording, and
        with `check` the single words of it that were not said."""
        f0, f1, ws = piece
        r0, r1, front, behind = long.widened(ev, f0, f1, ws)
        before, after = word_sounds[ws[0] - 1] if front else [], word_sounds[ws[-1] + 1] if behind else []
        at = r0 * speech.FRAME
        heard, spans = hear(r0, r1), [(a - at, b - at) for a, b in closed]
        score = _scorer(net, heard)
        open_score = lambda s, w: search.without(score(s, w), spans)
        gone: list[int] = []
        if check and good:
            here, _ = checks.unsaid(open_score, [before] * front + [word_sounds[w] for w in ws] + [after] * behind)
            if here is not None:
                here = here[front : front + len(ws)]
                ws, gone = [w for w, on in zip(ws, here) if on], [w for w, on in zip(ws, here) if not on]
                if not ws:
                    return search.Path(*[np.zeros(0)] * 5, 0.0), [], gone
        texts = [before] * front + [word_sounds[w] for w in ws] + [after] * behind
        sounds = [x for w in texts for x in w]
        own, count = slice(len(before), len(sounds) - len(after)), len(sounds) - len(before) - len(after)
        path, total = _search(open_score, texts, lengths=False)
        if path is None:  # no room for the words: spread them evenly and give no margins
            edges, unknown = np.linspace(f0, f1, count + 1) * speech.FRAME, np.full(count, np.nan)
            return search.Path(edges[:-1], edges[1:], unknown, unknown, unknown, 0.0), [], gone
        more: list[Extra] = []
        if check and good:
            path, more = _with_extra(score, heard, silenced[r0:r1], texts, path, spans, lengths=False)
            more = [x for x in more if front <= x.before <= front + len(ws)]
            for x in more:
                k = x.before - front
                x.start, x.end, x.before = x.start + at, x.end + at, int(ws[k]) if k < len(ws) else int(ws[-1]) + 1
        return search.Path(path.start[own] + at, path.end[own] + at, path.sure[own], path.start_spread[own], path.end_spread[own], total * count / len(sounds)), more, gone

    uncovered = ev.uncovered()
    # where no word is said: a little inside each passage, and up to the end of the recording when nothing else was heard there
    closed = [(a + long.INSIDE * speech.FRAME if i else 0.0, b - long.INSIDE * speech.FRAME if j < len(ev.heard) else len(lp) * speech.FRAME + 1.0) for (a, b), (i, j) in zip(uncovered, ev.extra)]
    good = ev.matched >= MATCHED
    silenced = lp
    if check and uncovered:  # these passages are known already
        silenced = lp.copy()
        for i, j in ev.extra:
            rows = slice(ev.heard[i][1], ev.heard[j - 1][2] + 1)
            silenced[rows], silenced[rows, 0] = -60, 0
    # the pieces do not depend on each other, so they are searched side by side
    placed = speech.with_help(place, long.pieces(ev), min(_at_once(), PIECES))
    for _, _, gone in placed:
        ev.said[gone] = False
    start, end, start_spread, end_spread = (np.concatenate([getattr(p, name) for p, _, _ in placed] or [np.zeros(0)]) for name in ("start", "end", "start_spread", "end_spread"))
    more: list[Extra] = []
    if uncovered:
        spoken = np.flatnonzero(ev.said)
        first, last = _ends([word_sounds[w] for w in spoken])
        middles = (start[first] + end[last]) / 2
        between = [int(np.searchsorted(middles, (a + b) / 2)) for a, b in uncovered]
        uncovered = []
        for k, room in zip(between, long.widest(ev, [(float(end[last[k - 1]]) if k else -np.inf, float(start[first[k]]) if k < len(spoken) else np.inf) for k in between])):
            if room:
                a, b, unit = room
                uncovered.append((a, b))
                more.append(Extra(a, b, int(spoken[k]) if k < len(spoken) else len(ev.said), [x for x in map(symbol, unit) if x]))
    for _, found, _ in placed:  # what lies between two pieces may be found from both sides
        more += [x for x in found if all(x.end <= y.start or x.start >= y.end for y in more)]
    more.sort(key=lambda x: x.start)
    return _Found(word_sounds, ev.said, start, end, start_spread, end_spread, sum(p.total for p, _, _ in placed), [(round(a, 2), round(b, 2)) for a, b in uncovered], more)


AT_EDGE = 0.03  # seconds: a word placed this close to the start or the end of the recording begins or ends there
POOR_FIT = 2.5  # under this the text is probably not what was said


def _finished(words: list[Word], uncovered: Sequence[tuple[float, float]], duration: float, shift: float, total: float, lp: np.ndarray, extra: Sequence[Extra] = ()) -> Alignment:
    """The result, moved by the seconds of silence that were taken off the front, with the verdict on the text."""
    extra = [replace(x, start=round(x.start + shift, 4), end=round(x.end + shift, 4)) for x in extra]
    if shift:
        for w in words:
            if w.said:
                w.start, w.end = round(w.start + shift, 4), round(w.end + shift, 4)
                for s in w.sounds:
                    s.start, s.end = round(s.start + shift, 4), round(s.end + shift, 4)
        uncovered = [(round(a + shift, 2), round(b + shift, 2)) for a, b in uncovered]
    said = [w for w in words if w.said]
    if said and said[0].start <= AT_EDGE:  # cut where the speech begins: no change into the first sound is there to hear
        said[0].start = 0.0
        if said[0].sounds:
            said[0].sounds[0].start = 0.0
    if said and said[-1].end >= duration - AT_EDGE:
        said[-1].end = round(duration, 4)
        if said[-1].sounds:
            said[-1].sounds[-1].end = round(duration, 4)
    n = sum(len(w.sounds) for w in words)
    if not n:
        return Alignment(words, list(uncovered), duration, None, "none of the text was found in the recording", extra)
    fit = round(checks.fit(total, n, lp), 2)
    poor = "the text does not seem to match the recording: check the text, the language and that there is speech"
    some = "less than half of the text was found in the recording" if 2 * len(said) < len(words) else None
    return Alignment(words, list(uncovered), duration, fit, poor if fit < POOR_FIT else some, extra)


KEPT = 1.0  # seconds of silence kept before the first and after the last sound heard
WORTH = 4.0  # seconds of silence at the ends that are worth taking off
SURE, LOUDER, ALONE = 0.5, 1.0, 25  # a sound heard at the ends is real when the speech model is this sure of it, when it is this much louder (natural log) than the quiet of the recording, or when it is one of three within so many rows on either side


def _really_heard(lp: np.ndarray, mel: np.ndarray | None = None) -> np.ndarray:
    """Rows in which a sound was heard. mel: the bands before leveling. With them a sound that the speech model imagined in a
    hiss does not count: it is unsure of it, there are no others around it, and it is no louder than the hiss."""
    best = lp.argmax(axis=1)
    heard = np.flatnonzero(best >= speech.FIRST_SOUND)
    if mel is None or not len(heard):
        return heard
    loud = mel.mean(axis=1)
    steps = np.minimum(heard[:, None] * speech.ROW_STEPS + np.arange(1, 14), len(loud) - 1)  # those around the middle of the row
    begins = heard[np.diff(best[heard], prepend=-1).astype(bool) | (np.diff(heard, prepend=-9) > 1)]  # one row for every sound
    others = np.searchsorted(begins, heard + ALONE, "right") - np.searchsorted(begins, heard - ALONE)
    real = (lp[heard, best[heard]] >= np.log(SURE)) | (loud[steps].max(axis=1) >= np.percentile(loud, 20) + LOUDER) | (others >= 3)
    return heard[real] if real.any() else heard


PAUSE, QUIETER = 1.0, 2.0  # seconds without a sound that are no silence yet, and how much quieter than the sounds (natural log) one is: loud noise can hide speech
UNEVEN, OFTEN, SHORTEST = 1.5, 0.25, 0.3  # soft speech goes up and down: so much louder than the quiet around it (natural log), in this share of a second. A silence is at least so many seconds


def _silences(lp: np.ndarray, mel: np.ndarray) -> list[tuple[float, float]]:
    """(start, end) in seconds of the inside of every long silence. mel: the bands before leveling."""
    heard = _really_heard(lp, mel)
    if not len(heard):
        return []
    loud = mel.mean(axis=1)
    level = np.median(loud[np.minimum(heard * speech.ROW_STEPS + 7, len(loud) - 1)]) - QUIETER
    at = np.concatenate([[0.0], heard * speech.FRAME + speech.FIRST_FRAME, [len(loud) * speech.STEP]])
    gaps = [(at[k] + PAUSE / 2, at[k + 1] - PAUSE / 2) for k in np.flatnonzero(np.diff(at) > PAUSE)]
    out = []
    for a, b in gaps:
        inside = loud[int(a / speech.STEP) : int(b / speech.STEP) + 1]
        if np.median(inside) >= level:
            continue
        up = inside >= np.percentile(inside, 20) + UNEVEN
        second = round(1 / speech.STEP) // 2 * 2 + 1
        even = np.convolve(np.pad(up.astype(float), second // 2, "edge"), np.ones(second) / second, "valid") < OFTEN
        edges = np.flatnonzero(np.diff(np.concatenate([[False], even, [False]]))) * speech.STEP
        out += [(max(a, a + p), min(b, a + q)) for p, q in zip(edges[::2], edges[1::2]) if q - p >= SHORTEST]
    return out


def _speech_only(lp: np.ndarray, n: int, mel: np.ndarray | None = None) -> tuple[int, int]:
    """Samples from which to which there is speech, when `n` samples have a long silence at the ends.

    With many seconds of silence beside them, words are placed less exactly, and the text seems to fit less well.
    mel: the bands before leveling, see `_really_heard`."""
    heard = _really_heard(lp, mel)
    if not len(heard):
        return 0, n
    row, keep = speech.ROW_SAMPLES, int(KEPT / speech.FRAME)
    a, b = max(0, int(heard[0]) - keep) * row, min(n, (int(heard[-1]) + keep + 2) * row)
    return (a, b) if n - (b - a) >= WORTH * SAMPLE_RATE else (0, n)
