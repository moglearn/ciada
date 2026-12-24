"""`align`: a recording and what was said in, the time of every word and sound out."""

from __future__ import annotations

import copy
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

from . import check as checks
from . import formats, letters, long, network, search, speech
from .audio import SAMPLE_RATE, load_audio, raise_by, with_floor
from .echo import reduce_echo
from .codes import known
from .sounds import symbol, unit_table, units
from .text import LANGUAGES as RULE_LANGUAGES
from .text import OTHER_WAYS, arabic_words, fill_unreadable, insert_vowels, numbers, prefer, settle, share_silent, simple, sounds_for

MOST_SOUNDS = 50  # sounds a second: twice the fastest speech
TOO_SHORT = "the recording is too short for this text"
AROUND = 50  # rows (1 s) of audio on either side of a piece that the networks also hear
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
    hand-placed edges in ten languages, about three real edges in four lay within this distance.
    """

    text: str
    start: float | None
    end: float | None
    start_margin: float | None = None
    end_margin: float | None = None
    said: bool = True
    sounds: list[Sound] = field(default_factory=list)


_GAP = 0.015  # seconds between two words that make a pause


@dataclass
class Alignment:
    """words: every word of the text, in order. uncovered: (start, end) of speech the text does not
    have, reported for recordings longer than 30 s. duration: seconds of audio.
    fit: how well the text and the recording belong together: about 6 for clear speech and its own
        words, under 3 for nearly all other words (see `check.fit`).
    warning: set when the text and the recording do not seem to belong together; the times are then
        a guess, whatever their margins say."""

    words: list[Word]
    uncovered: list[tuple[float, float]]
    duration: float
    fit: float | None = None
    warning: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def tightened(self, file_edge: float = 0.1, pause: float = 0.01) -> "Alignment":
        """A copy for corpora that mark words tightly, or cut their files at the first and last word.

        file_edge: a first word that starts this close to the start of the recording starts there, and
            a last word that ends this close to its end ends there. Seconds.
        pause: how far a word's edge beside a pause moves into the word. Seconds, never more than a
            third of the word."""
        new = copy.deepcopy(self)
        said = [w for w in new.words if w.said]
        old = [(w.start, w.end) for w in said]
        for i, (w, (a, b)) in enumerate(zip(said, old)):
            most = min(pause, (b - a) / 3)
            if i == 0 or a - old[i - 1][1] > _GAP:
                w.start = 0.0 if i == 0 and a < file_edge else round(a + most, 4)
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
        """The alignment as a Praat TextGrid with a "words" and a "sounds" tier. Words that were not said are left out."""

        def tier(name: str, marks: list[tuple[float, float, str]]) -> list[str]:
            rows, at = [], 0.0
            for i, (a, b, label) in enumerate(marks):  # Praat wants the whole time line covered, so pauses become empty intervals
                a = max(min(a, self.duration - 0.001 * (len(marks) - i)), at)
                b = max(b, a + 0.001)  # an interval cannot be empty; a sound squeezed to nothing still shows
                if a > at + 0.005:
                    rows.append((at, a, ""))
                else:  # no pause worth an interval of its own
                    a = at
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


# what ends a word although no space is written: a zero-width space, a long dash, dots of omission
_BREAKS = re.compile("[\u200b\ufeff]|(?<=\\w)(?:[\u2014\u2015\u2026]|\\.{3,}|--+)(?=\\w)")
# letters in another dress: full- and half-width forms, mathematical alphabets, joined letters, Arabic letters by position
_DRESSED = re.compile("[\ufb00-\ufb06\ufb1d-\ufdff\ufe70-\ufefc\uff01-\uff9f\U0001d400-\U0001d7ff]+")
_UNSEEN = re.compile("[\u00ad\u200e\u200f\u202a-\u202e\u2060\u2066-\u2069\ufe00-\ufe0f]")  # soft hyphens and writing-direction marks


def plain(word: str) -> str:
    """The word in ordinary letters, without marks that are not seen."""
    return _DRESSED.sub(lambda m: unicodedata.normalize("NFKC", m[0]), _UNSEEN.sub("", word))


def split(text: str, language: str | None = None) -> list[str]:
    """Words of a sentence: split at spaces, tokens without a letter or digit dropped, but for a sign that is said ("50 %", "Marks & Spencer").

    Chinese is written without spaces, so there every character is a word, and so is a number or a
    run of Latin letters. Japanese is cut into words by pyopenjtalk unless it already is, and Thai
    by pythainlp (`pip install "ciada[th]"`); to cut Thai yourself, give its words as a list.
    """
    text = _BREAKS.sub(" ", text)
    lettered = lambda t: any(unicodedata.category(c)[0] in "LN" or c in "۽۾" for c in t)  # the two Sindhi signs are words
    code = known(language) if language else ""
    if code == "ja" and max(map(len, re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]+", text)), default=0) > 8:  # not cut into words by whoever wrote it
        from .text.reader import japanese_words

        return japanese_words(text)
    tokens = text.split()
    digit = lambda i: 0 <= i < len(tokens) and any(c.isdigit() for c in tokens[i])
    said = lambda i, t: code in numbers.LANGUAGES and (t == "&" or t.strip("(),.;:") in tuple("%°$€£¥₹₩₽") and (digit(i - 1) or digit(i + 1)))
    tokens = [t for i, t in enumerate(tokens) if lettered(t) or said(i, t)]
    if code in ("zh", "yue"):
        tokens = [c for t in tokens for c in re.findall(r"[$€£¥￥]?\d+(?:[.,:]\d+)*(?:\s?[%％°℃℉]C?|[A-Za-z]+(?:/[A-Za-z]+)?²?)?|[A-Za-z][A-Za-z0-9]*|\w", unicodedata.normalize("NFKC", t)) if lettered(c)]
    if code == "th":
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
    return [str(w) for w in words]


def given(sounds, words: list[str]) -> tuple[list[str], list[list[str]]]:
    """The words and their sounds when the caller gives the sounds."""
    word_sounds = [list(w) for w in sounds]
    if not words:
        words = ["".join(map(str, w)) for w in word_sounds]
    if len(words) != len(word_sounds) or not word_sounds or not all(word_sounds) or not all(isinstance(s, str) for w in word_sounds for s in w):
        raise ValueError("sounds must hold one non-empty list of IPA strings per word of the text")
    for text, w in zip(words, word_sounds):
        if not any(units(s) for s in w):
            raise ValueError(f"no IPA symbol in the sounds of {text!r}: {w}. Sounds must be IPA, such as ['h', 'ə', 'l', 'oʊ'], not ARPABET or X-SAMPA")
    return words, word_sounds


def _monotone(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    start = np.maximum.accumulate(start)
    end = end.copy()
    end[:-1] = np.minimum(end[:-1], start[1:])
    return start, np.maximum(end, start)


def _build(words, word_sounds, said, start, end, start_spread, end_spread, duration: float) -> list[Word]:
    """start, end, spreads: one value per sound of the words that were said, in order."""
    if not len(start):
        return [Word(text, None, None, said=False) for text in words]
    start, end = _monotone(np.minimum(start, duration), np.minimum(end, duration))  # the last 5 ms step may reach past the audio
    out, k = [], 0
    for text, sounds, ok in zip(words, word_sounds, said):
        if not ok:
            out.append(Word(text, None, None, said=False))
            continue
        n = len(sounds)
        margins = [None, None]
        if start_spread is not None and np.isfinite(start_spread[k]):
            margins = [checks.ranges(start_spread[k])[2], checks.ranges(end_spread[k + n - 1])[2]]
        out.append(Word(text, round(float(start[k]), 4), round(float(end[k + n - 1]), 4), margins[0], margins[1], True,
                        [Sound(s, round(float(start[k + i]), 4), round(float(end[k + i]), 4)) for i, s in enumerate(sounds)]))  # fmt: skip
        k += n
    return out


def _flat(word_sounds):
    return [s for w in word_sounds for s in w], [i for i, w in enumerate(word_sounds) for _ in w]


def languages() -> tuple[str, ...]:
    """Languages with a reader of their own. Text in any other language is read letter by letter
    at the commonest value of each letter (see `ciada.text.simple.read_any`), or pass `sounds=`."""
    return tuple(sorted((set(RULE_LANGUAGES) | set(simple.LANGUAGES) | set(letters.LANGUAGES())) - {"*"}))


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
    code = known(language)
    if code in VOWELS_BY_EAR:
        return True
    if code in RULE_LANGUAGES or code in simple.LANGUAGES or code in letters.LANGUAGES():
        return False
    letters_ = [c for w in words for c in str(w) if c.isalpha()]
    abjad = sum(0x0590 <= ord(c) <= 0x08FF or 0xFB1D <= ord(c) <= 0xFEFC for c in letters_)
    return bool(letters_) and abjad > len(letters_) / 2


def _english(word: str) -> list[str] | None:
    return letters.default().read([word], "en")[0]


def _initials(word: str) -> list[str] | None:
    """The names of the letters in English: MRI, IOC."""
    ways = numbers.readings([word], "en") if word.isascii() and word.isupper() and 1 < len(word) < 6 else {}
    return _in_sounds(ways[0][0][0], {}) if ways and len(ways[0]) == 1 else None


def _latin(word: str) -> bool:
    return len(word) >= 3 and word.isascii() and word.isalpha() and any(c in "aeiouy" for c in word.lower())


def _foreign_ways(word: str) -> list[list[str]]:
    """A word in Latin letters inside a text in another script: by its letters' commonest values, or the English way."""
    return [w for w in (simple.read_any(word.lower()), _english(word)) if w]


def _foreign_name(word: str, own) -> list[str] | None:
    """A word the language's reader could not read because it is in Latin letters, most often a name: the
    first of its `_foreign_ways`. A word that mixes the two (a Latin name with an ending in
    the language's own script) is read piece by piece, `own` reading the pieces in its script.
    Short all-consonant runs are left alone: they are usually spelled out letter by letter, which the audio fills in better."""
    w = str(word).lower()
    plain = "".join({"ł": "l", "ø": "o", "đ": "d", "ß": "ss", "æ": "ae", "œ": "oe"}.get(c, unicodedata.normalize("NFD", c)[0]) for c in w)
    if plain != w and own(plain):
        return own(plain)  # a foreign accent on letters the reader knows
    if _initials(word):
        return _initials(word)
    if _latin(w):
        return _foreign_ways(w)[0]
    runs = re.findall(r"[a-zA-Z]+|[^a-zA-Z]+", str(word))
    if len(runs) < 2:
        return None
    out: list[str] = []
    for t in runs:
        out += (_initials(t) or (_foreign_ways(t)[0] if _latin(t) else None) if t.isascii() else own(t.lower())) or []
    return out or None


def _in_sounds(way: str, sounds: dict[str, list[str]]) -> list[str] | None:
    """A way of saying something, in words and /sounds/, as sounds; None when a word of it could not be read."""
    out: list[str] = []
    for t in re.findall(r"/[^/]+/|[^\s/]+", way):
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
    said = {t for p in parts.values() for ways in p for w in ways for t in re.findall(r"/[^/]+/|[^\s/]+", w) if t[0] != "/"}
    said_ = sorted(said)
    if language in ("zh", "yue"):  # read in context, so one at a time
        sounds = {t: _spell([t], language)[0] for t in said_}
    else:
        sounds = dict(zip(said_, _spell(said_, language)))
    out = {}
    for k, p in parts.items():
        found = []
        for ways in p:
            read_ = [s for s in (_in_sounds(w, sounds) for w in ways) if s is not None]
            unique = list({tuple(s): s for s in read_}.values())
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
    language = known(language)
    words = [plain(w) for w in words]
    ways = ways_to_say(words, language)
    sounds = _spell(words, language)
    for k, parts in ways.items():
        sounds[k] = [s for p in parts for s in p[0]]
    if any(_latin(bare(w)) for w in words) and not _reads_latin(language):
        for k, w in enumerate(words):
            if k not in ways and _latin(bare(w)) and sounds[k] == (both := _foreign_ways(bare(w)))[0]:
                ways[k] = [both]
    return share_silent(sounds, ways), ways


_PARTS = re.compile(r"(?:[/\\+&]|(?<=\w)[-\u2010-\u2015_.\u2026](?=\w))+")


def _spell(words: Sequence[str], language: str) -> list:
    """`_spell_whole`, with a compound written with a slash or a dash ("and/or", "x-ray") read part by part."""
    words = [bare(w) for w in words]
    at = re.compile(r"[/\\]") if language in ("fr", "ru") else _PARTS  # these two readers know their dashes
    parts = [[p for p in at.split(w) if any(c.isalnum() for c in p)] or [w] for w in words]
    if all(len(p) == 1 for p in parts):
        return _spell_whole(words, language)
    whole = _spell_whole([p[0] if len(p) == 1 else w for w, p in zip(words, parts)], language)
    for k, p in enumerate(parts):
        if len(p) > 1:
            read_ = _spell_whole(p, language)
            if all(read_):
                whole[k] = [s for w in read_ for s in w]
    return whole


def _spell_whole(words: Sequence[str], language: str) -> list:
    """Every word by the language's reader: hand-written readers first, then the table readers, then the
    letter model (English); a code none of them knows is read by the any-language reader."""
    code = language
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


def read(words: Sequence[str], language: str, log_probs: np.ndarray, spelled: tuple | None = None) -> list[list[str]]:
    """The sounds of each word, from its spelling (`spelled`, if that was done already); where a number or
    short form can be said in several ways the recording picks, a word no reader can read takes the sounds
    heard in its place, and a word is read another way (`OTHER_WAYS`) where the recording clearly has it."""
    sounds, ways = _open(words, language) if spelled is None else spelled
    sounds = settle(sounds, ways, log_probs, units)
    if all(s is None for s in sounds) and any(c.isalpha() for w in words for c in w):
        raise ValueError(f"none of the words could be read as {language!r}: check the language code, or pass sounds=")
    sounds = fill_unreadable(sounds, log_probs, units, symbol, weights=[max(len(bare(w)), 1) for w in words])
    find = OTHER_WAYS.get(known(language))
    if find:
        others = {k: w for k, w in find([bare(plain(w)) for w in words], sounds).items() if k not in ways}
        sounds = prefer(sounds, others, log_probs, units)
    return sounds


def _prepare(wav: np.ndarray, words: Sequence[str], language: str | None):
    """The mel bands before levelling, and the words read by spelling: what does not wait for the speech model."""
    return speech.raw_mel(wav), None if language is None else _open(words, language)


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
    language = known(language) if language is not None else None
    words = words_of(text, language)
    if sounds is not None:
        words, word_sounds = given(sounds, words)
    elif not words:
        raise ValueError("no words to align: text is empty")
    elif language is None:
        raise ValueError(f"give language= (one of {', '.join(languages())}) or the sounds of each word as sounds=")

    if float(wav.min()) == float(wav.max()):
        raise ValueError("the recording is silent: every sample is the same")
    wav = with_floor(reduce_echo(wav * np.float32(raise_by(wav))))
    own = language if sounds is None else None
    if speech.THREADS == 1:
        lp, layers = speech.default()(wav)
        mel, spelled = _prepare(wav, words, own)
    else:  # the speech model leaves cores idle, so the rest is done beside it
        with ThreadPoolExecutor(1) as beside:
            prepared = beside.submit(_prepare, wav, words, own)
            lp, layers = speech.default()(wav)
            mel, spelled = prepared.result()
    a, b = _speech_only(lp, len(wav))
    shift = a / SAMPLE_RATE
    if b - a < len(wav):
        wav = wav[a:b]
        lp, layers = speech.default()(wav)
        mel = speech.raw_mel(wav)
    mel = speech.level(mel, on=speech.active(mel, lp))
    net = network.default()
    if sounds is None:
        word_sounds = read(words, language, lp, spelled)
    by_ear = sounds is None and _vowels_by_ear(language, words)
    tried = VOWELS_TRIED.get(language, ("a", "i", "u"))

    if duration <= LONG:
        if sum(len(w) for w in word_sounds) > len(wav) / SAMPLE_RATE * MOST_SOUNDS:
            raise ValueError(TOO_SHORT)
        heard = net.listen(mel, layers, lp)
        if by_ear and known(language) == "ar":
            word_sounds = arabic_words.by_ear([bare(plain(w)) for w in words], word_sounds, lp, units)
        elif by_ear:
            flat, word = _flat(word_sounds)
            first = search.decode(net.pairs(heard, flat, word), word)
            if first is not None:
                word_sounds = insert_vowels(word_sounds, _spans(word_sounds, first), lp, units, candidates=tried)
        said = np.ones(len(words), bool)
        if check:
            said, path = checks.unsaid(net, heard, word_sounds)
        else:
            flat, word = _flat(word_sounds)
            path = search.decode(net.pairs(heard, flat, word), word)
        if path is None:
            raise ValueError(TOO_SHORT)
        if path.sure.mean() < search.UNSURE or search.too_long(path):
            flat, word = _flat([w for w, here in zip(word_sounds, said) if here])
            scores = net.pairs(heard, flat, word)
            path, scores = search.let_go(scores, word, path)
            if path.sure.mean() < search.UNSURE:
                path = search.with_lengths(scores, word, flat, path)
        return _finished(_build(words, word_sounds, said, path.start, path.end, path.start_spread, path.end_spread, len(wav) / SAMPLE_RATE), [], duration, shift, path.total, lp)

    # a long recording: line it up roughly, then search it piece by piece
    cache: dict = {}

    def hear(f0: int, f1: int):
        """What the networks hear from row f0 to row f1 (the last row: to the end of the audio), with what lies around it."""
        a, b = max(0, f0 - AROUND), min(len(lp), f1 + AROUND)
        heard = net.listen(mel[4 * a : None if b == len(lp) else 4 * b], layers[a:b], lp[a:b])
        return heard.part(4 * (f0 - a), None if f1 >= len(lp) else 4 * (f1 - a))

    def listen(f0: int, f1: int):
        if cache.get("rows") != (f0, f1):
            cache["rows"], cache["heard"] = (f0, f1), hear(f0, f1)
        return cache["heard"]

    def line_up():
        return long.Evidence(lp, [[u for s in w for u in units(s)] for w in word_sounds], unit_table())

    ev = line_up()
    if by_ear:  # add the vowels the script leaves out first: without them the text looks shorter than the speech
        word_sounds = list(word_sounds)
        for f0, f1, ws in long.pieces(ev):
            part = [word_sounds[w] for w in ws]
            if known(language) == "ar":
                for w, with_vowels in zip(ws, arabic_words.by_ear([bare(plain(words[w])) for w in ws], part, lp[f0:f1], units)):
                    word_sounds[w] = with_vowels
                continue
            flat, word = _flat(part)
            path = search.decode(net.pairs(listen(f0, f1), flat, word), word)
            if path is not None:
                for w, with_vowels in zip(ws, insert_vowels(part, _spans(part, path), lp[f0:f1], units, candidates=tried)):
                    word_sounds[w] = with_vowels
        ev = line_up()

    def score(f0: int, f1: int, part) -> float:
        flat, word = _flat(part)
        if not flat:
            raise ValueError("nothing left")
        z = search.total(net.pairs(listen(f0, f1), flat, word), word)
        if not z > search.NEG / 2:
            raise ValueError("too short")
        return z

    long.refine(ev, word_sounds, score, at_once=1 if speech.THREADS == 1 else 4)
    cache.clear()
    cut = long.pieces(ev)

    def place(piece):
        f0, f1, ws = piece
        r0, r1, front, behind = long.widened(ev, f0, f1, ws)
        flat, word = _flat([word_sounds[w] for w in ([ws[0] - 1] if front else []) + ws + ([ws[-1] + 1] if behind else [])])
        scores = net.pairs(hear(r0, r1), flat, word)
        path = search.decode(scores, word)
        if path is not None and search.too_long(path):
            path, _ = search.let_go(scores, word, path)
        own = slice(len(word_sounds[ws[0] - 1]) if front else 0, len(flat) - (len(word_sounds[ws[-1] + 1]) if behind else 0))
        if path is not None:  # in seconds from the start of the recording, without the borrowed words
            at = r0 * speech.FRAME
            path = path._replace(start=path.start[own] + at, end=path.end[own] + at, start_spread=path.start_spread[own], end_spread=path.end_spread[own], total=path.total * len(flat[own]) / len(flat))
        return flat[own], path

    # the pieces do not depend on each other, so a few are searched at a time
    with ThreadPoolExecutor(min(1 if speech.THREADS == 1 else 4, max(len(cut), 1))) as pool:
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
        start += list(path.start)
        end += list(path.end)
        spread_a += list(path.start_spread)
        spread_b += list(path.end_spread)
    uncovered = [(round(a, 2), round(b, 2)) for a, b in ev.uncovered()]
    total = sum(path.total for _, path in placed if path is not None)
    return _finished(_build(words, word_sounds, ev.said, start, end, np.array(spread_a), np.array(spread_b), len(wav) / SAMPLE_RATE), uncovered, duration, shift, total, lp)


AT_EDGE = 0.03  # seconds: a word placed this close to the start or the end of the recording begins or ends there
POOR_FIT = 2.7  # under this the text is probably not what was said


def _finished(words: list[Word], uncovered, duration: float, shift: float, total: float, lp: np.ndarray) -> Alignment:
    """The result, moved by the seconds of silence that were taken off the front, with the verdict on the text."""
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
        return Alignment(words, uncovered, duration, None, "none of the text was found in the recording")
    fit = round(checks.fit(total, n, lp), 2)
    poor = "the text does not seem to match the recording: check the text, the language and that there is speech"
    return Alignment(words, uncovered, duration, fit, poor if fit < POOR_FIT else None)


KEPT = 1.0  # seconds of silence kept before the first and after the last sound heard
WORTH = 4.0  # seconds of silence at the ends that are worth taking off


def _speech_only(lp: np.ndarray, n: int) -> tuple[int, int]:
    """Samples from which to which there is speech, when `n` samples have a long silence at the ends.

    With many seconds of silence beside them, words are placed less exactly."""
    heard = np.flatnonzero(lp.argmax(axis=1) >= speech.FIRST_SOUND)
    if not len(heard):
        return 0, n
    row, keep = int(speech.FRAME * SAMPLE_RATE), int(KEPT / speech.FRAME)
    a, b = max(0, int(heard[0]) - keep) * row, min(n, (int(heard[-1]) + keep + 2) * row)
    return (a, b) if n - (b - a) >= WORTH * SAMPLE_RATE else (0, n)


def _one(item, language, check):
    try:
        if not isinstance(item, (tuple, list)) or not 2 <= len(item) <= 3:
            raise ValueError("each item must be (audio, text) or (audio, text, language)")
        audio, text, *own = item
        return align(audio, text, own[0] if own else language, check=check)
    except Exception as e:  # noqa: BLE001  (handed back in place of the result)
        return e


def _some(items, language, check):
    return [_one(item, language, check) for item in items]


def _started(jobs) -> bool:
    return any(job.done() and job.exception() is None for _, job in jobs)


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
    from concurrent.futures.process import BrokenProcessPool

    items = list(items)
    if workers is None:
        workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    workers = max(1, min(int(workers), len(items)))
    if workers <= 1:
        return [_one(item, language, check) for item in items]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_worker) as pool:
        size = max(1, len(items) // (workers * 8))
        jobs = [(k, pool.submit(_some, items[k : k + size], language, check)) for k in range(0, len(items), size)]
        out: list = []
        for k, job in jobs:
            try:
                out += job.result()
            except BrokenProcessPool:
                if not _started(jobs):  # no worker ever came up: the caller's script starts itself again, or the models are missing
                    raise
                out += [RuntimeError("the worker process died (out of memory?) before this recording was done")] * len(items[k : k + size])
        return out
