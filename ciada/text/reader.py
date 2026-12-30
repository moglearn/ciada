"""One call for the languages with a hand-written reader: written words in, sounds out. `simple` has the table-driven ones.

`sounds_for` picks the reader for the language. A word no reader can handle comes back as None,
ready for `choose.fill_unreadable`. Mandarin and Cantonese are written in characters, so their
readings come from an optional package first (pypinyin, pycantonese) and the reader does the rest.
Japanese with kanji is turned into kana by pyopenjtalk, also optional, and then read as kana.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable, Iterator, Sequence

from .arabic import read_arabic_script, read_hebrew
from .cantonese import read_jyutping
from .french import read_french
from .greek import read_greek
from .japanese import long_after, read_kana
from .korean import read_hangul
from .mandarin import read_pinyin
from .marks import half_width, with_marks
from .russian import read_russian
from .spanish import read_spanish
from .tamil import read_tamil
from .thai import read_thai
from .vietnamese import read_vietnamese

Sounds = list[str] | None


def _each(read: Callable[[str], Sounds]) -> Callable[[Sequence[str]], list[Sounds]]:
    return lambda words: [read(w) for w in words]


def _vietnamese(words: Sequence[str]) -> list[Sounds]:
    out: list[Sounds] = []
    for word in words:  # a "word" may be several written syllables
        sounds: Sounds = []
        for syllable in word.split():
            part = read_vietnamese(syllable)
            if part is None:
                sounds = None
                break
            sounds += part
        out.append(sounds or None)
    return out


def _per_character(words: Sequence[str], syllables: Sequence[str | None], read: Callable[[str], Sounds]) -> list[Sounds]:
    """Share one reading per character out over the words."""
    out: list[Sounds] = []
    i = 0
    for word in words:
        sounds: Sounds = []
        for syllable in syllables[i : i + len(word)]:
            part = read(syllable) if syllable else None
            if part is None:
                sounds = None
                break
            sounds += part
        i += len(word)
        out.append(sounds or None)
    return out


def _mandarin(words: Sequence[str]) -> list[Sounds]:
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError as e:  # pragma: no cover
        raise ImportError('Mandarin in characters needs pypinyin: pip install "ciada[zh]"') from e
    text = "".join(words)
    # the whole sentence at once, so characters with two readings are read in context
    syllables = lazy_pinyin(text, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda run: [None] * len(run))
    if len(syllables) != len(text):
        return [None] * len(words)
    return _per_character(words, syllables, read_pinyin)


def _cantonese(words: Sequence[str]) -> list[Sounds]:
    try:
        import pycantonese
    except ImportError as e:  # pragma: no cover
        raise ImportError('Cantonese in characters needs pycantonese: pip install "ciada[yue]"') from e
    text = "".join(words)
    syllables: list[str | None] = []
    for chunk, jyutping in pycantonese.characters_to_jyutping(text):
        parts = _split_jyutping(jyutping) if jyutping else []
        syllables += parts if len(parts) == len(chunk) else [None] * len(chunk)
    if len(syllables) != len(text):
        return [None] * len(words)
    return _per_character(words, syllables, read_jyutping)


def _is_kana(word: str) -> bool:
    return all(0x3040 <= ord(c) <= 0x30FF or c in "ー・" for c in word)


def japanese_morphemes(text: str) -> list[tuple[str, str]]:
    """A Japanese sentence as (written form, reading in katakana) per word. A mark that is not said has no reading.

    Kanji have several readings and the right one depends on the sentence, so this needs a
    dictionary: Open JTalk, through the optional package pyopenjtalk-plus.
    """
    try:
        import pyopenjtalk
    except ImportError as e:  # pragma: no cover
        raise ImportError('Japanese written with kanji needs pyopenjtalk-plus: pip install "ciada[ja]"') from e
    out = []
    for m in (m for part in _in_reach(text) for m in pyopenjtalk.run_frontend(part)):
        reading = m["pron"].replace("’", "")
        spoken = m["pos"] != "記号" or m["pos_group1"] == "アルファベット"  # the C of ビタミンC is filed under signs
        out.append((m["string"], reading if spoken and _is_kana(reading) else ""))
    return out


def _in_reach(text: str) -> Iterator[str]:
    """The text in parts that Open JTalk takes, which gives up on about 5,000 characters: cut after sentences, else after a comma or a space."""
    while len(text) > _REACH:
        cut = max(text.rfind(c, 0, _REACH) for c in "。！？!?\n") + 1 or max(text.rfind(c, 0, _REACH) for c in "、, 　") + 1 or _REACH
        yield text[:cut]
        text = text[cut:]
    yield text


_REACH = 2000
_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
_COUNTED = "〇一二三四五六七八九十百千万億兆．点.0123456789"  # what the words of a number are written with
_WITH_SCALE = re.compile(r"\d+(?:[.,]\d+)*(?:[百千万億兆]+(?:\d+(?:[.,]\d+)*)?)+")  # 200万, 1億2000万
_WRITTEN = re.compile(r"[^\W_]")
_DASHES = str.maketrans("\u2010\u2011\u2012\u2013\u2014\u2212", "------")
_FAR = 12  # characters: a word of the dictionary found further on than this is another one that looks the same


def _japanese_places(text: str) -> list[tuple[int, int, str]]:
    """Where each word of the dictionary stands in `text`: (from, to, reading), in order and with no overlap.

    Open JTalk rewrites on the way: digits come back as number words (247: 二, 百, 四, 十, 七), 髙 as 高, a dash as
    another dash. A word that is not there as it came back gets what is left before the next one that is, and
    what no word accounts for is listed with no reading: every letter and digit of the text is in one place."""
    same = lambda t: unicodedata.normalize("NFKC", t).translate(_DASHES)
    seen = text.translate(_DASHES)
    out: list[tuple[int, int, str]] = []
    pos, waiting, in_number = 0, "", False

    def leave(end: int) -> None:
        """What is written before `end` and has no word of its own: numbers, and runs of letters."""
        nonlocal pos, waiting
        runs = [m.span() for m in re.finditer(r"\d+(?:[.,:]\d+)*|[^\W\d_]+(?:[-'’.][^\W\d_]+)*", seen[pos:end])]
        if waiting and runs:
            out.append((pos + runs[0][0], pos + runs[-1][1], waiting))
        else:
            out.extend((pos + a, pos + b, "") for a, b in runs)
        if waiting and not runs and out:  # nothing is left for it: it belongs to the word before
            out[-1] = (*out[-1][:2], out[-1][2] + waiting)
        pos, waiting = max(pos, end), ""

    for written, reading in japanese_morphemes(text):
        written = same(written)
        if not _WRITTEN.search(written) and not reading:
            continue
        ahead = _WRITTEN.search(seen, pos)
        at = ahead.start() if ahead else len(seen)
        here = seen.find(written, pos, at + len(written))
        rest = written.lstrip(_COUNTED)
        if here < 0 and in_number and not rest:  # one more word of the number
            out[-1] = (*out[-1][:2], out[-1][2] + reading)
            continue
        number = _NUMBER.match(seen, at) if here < 0 and rest != written else None
        if number:
            leave(at)
            end = number.end()
            if rest and seen.startswith(rest, end):  # 1日 comes back as 一日
                end += len(rest)
            out.append((at, end, reading))
            pos, in_number = end, not rest
            continue
        in_number = False
        if here < 0:
            here = seen.find(written, at, at + _FAR + len(waiting) + len(written))
        if here < 0:
            waiting += reading
            continue
        leave(here)
        pos = here + len(written)
        out.append((here, pos, reading))
    leave(len(seen))
    return out


def _latin_run(t: str) -> bool:
    return t.isascii() and t.isalpha()


def japanese_words(text: str) -> list[str]:
    """The words of a Japanese sentence as they are written. A number stays one word, with the 万 or 億 behind it."""
    text = half_width(text)
    out: list[str] = []
    end = 0
    for a, b, _ in _japanese_places(text):
        if out and a == end and (_WITH_SCALE.fullmatch(out[-1] + text[a:b]) or _latin_run(out[-1][-1] + text[a])):  # it cuts the mm of 5 mm in two
            out[-1] += text[a:b]
        else:
            out.append(text[a:b])
        end = b
    return with_marks(out, text)


def _japanese(words: Sequence[str]) -> list[Sounds]:
    if all(_is_kana(w) for w in words):
        return [read_kana(w) for w in words]
    for k in range(1, len(words)):  # two numbers side by side would be read as one
        if words[k][0].isdigit() and words[k - 1][-1].isdigit():
            return _japanese(words[:k]) + _japanese(words[k:])
    # read the sentence whole, then hand each reading to the word its first character falls in
    words = [unicodedata.normalize("NFKC", w) for w in words]  # Open JTalk hands digits and Latin letters back full width
    start, text = [], ""
    for w in words:
        if text and _latin_run(text[-1] + w[0]):  # CD | ROM is not CDROM
            text += "-"
        start.append(len(text))
        text += w
    kana = [""] * len(words)
    k = 0
    glued: set[int] = set()
    for a, b, reading in _japanese_places(text):
        while k + 1 < len(words) and start[k + 1] <= a:
            k += 1
        across = [k]
        while across[-1] + 1 < len(words) and start[across[-1] + 1] < b:
            across.append(across[-1] + 1)
        if len(across) == 1:
            kana[k] += reading
        elif any(c.isdigit() for c in text[a:b]):  # 10 | 日 is said とおか: cut where the writing is cut
            for i, part in zip(across, _cut(reading, len(across))):
                kana[i] += part
        else:
            glued |= set(across)
    for i in glued:  # one word of the dictionary for several of the text (欧州 | 連合): read each by itself
        kana[i] = "".join(reading for _, reading in japanese_morphemes(words[i])) or (words[i] if _is_kana(words[i]) else "")
    for i in range(1, len(words)):  # the う of 行きましょ | う makes the vowel before it long
        if kana[i].startswith("ー"):
            kana[i] = long_after(kana[i - 1]) + kana[i][1:]
    out = [read_kana(x) if x else None for x in kana]
    # a word in Latin letters that Open JTalk does not know comes back letter by letter ("W, I, N, D, ..."): better read as a word
    word_like = lambda w: len(w) > 2 and w.isascii() and w.isalpha() and not w.isupper() and re.search("[aeiouy]", w.lower())
    return [None if s and word_like(w) and len(s) > 1.5 * len(w) else s for w, s in zip(words, out)]


def _cut(kana: str, parts: int) -> list[str]:
    """The reading in that many parts of about the same length; a small kana, ー, ッ and ン stay with what is before them."""
    beats = re.findall(r".[ァィゥェォャュョヮーッンぁぃぅぇぉゃゅょゎっん]*", kana)
    at = [round(i * len(beats) / parts) for i in range(parts + 1)]
    return ["".join(beats[a:b]) for a, b in zip(at, at[1:])]


def _thai(words: Sequence[str]) -> list[Sounds]:
    """Each word by itself; the sign ๆ says the word before it again, whether it is written against it or apart."""
    out: list[Sounds] = []
    for w in words:
        stem = str(w).rstrip("ๆ")
        again = bool(stem) and stem != w
        sounds = read_thai(stem) if stem else (out[-1] if out else None)
        out.append(sounds * 2 if sounds and again else sounds)
    return out


def _split_jyutping(run: str) -> list[str]:
    """"jyun4loi4" -> ["jyun4", "loi4"]: each syllable ends in its tone number."""
    out, cur = [], ""
    for ch in run.replace(" ", ""):
        cur += ch
        if ch.isdigit():
            out.append(cur)
            cur = ""
    return out + ([cur] if cur else [])


_READERS: dict[str, Callable[[Sequence[str]], list[Sounds]]] = {
    "ar": _each(lambda w: read_arabic_script(w, "ar")),
    "ur": _each(lambda w: read_arabic_script(w, "ur")),
    "fa": _each(lambda w: read_arabic_script(w, "fa")),
    "ps": _each(lambda w: read_arabic_script(w, "ps")),
    "sd": _each(lambda w: read_arabic_script(w, "sd")),
    "he": _each(read_hebrew),
    "el": _each(read_greek),
    "es": _each(read_spanish),
    "fr": _each(read_french),
    "ja": _japanese,
    "ko": _each(read_hangul),
    "ru": _each(read_russian),
    "ta": _each(read_tamil),
    "th": _thai,
    "vi": _vietnamese,
    "zh": _mandarin,
    "yue": _cantonese,
}

LANGUAGES = tuple(sorted(_READERS))


def sounds_for(words: Sequence[str], lang: str) -> list[Sounds]:
    """The sounds of each word of a sentence, or None for a word the language's reader cannot read.

    lang: a code from `LANGUAGES` ("zh-CN" and the like are read as "zh"). Japanese in kana is
    read directly; with kanji it goes through pyopenjtalk first. Arabic and Urdu come back without their unwritten short vowels: pass the result
    through `choose.insert_vowels`.
    """
    code = lang if lang in _READERS else lang.split("-")[0].lower()
    if code not in _READERS:
        raise ValueError(f"no reader for {lang!r}; have {', '.join(LANGUAGES)}")
    return _READERS[code]([str(w).strip() for w in words])
