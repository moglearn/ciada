"""The letter model: spelling to sounds for a language whose spelling is too irregular for a table of rules (English).

A small network reads a word letter by letter and says for each letter which sounds it stands
for: none, one, or a few. It learned English spelling from the CMU Pronouncing Dictionary, so it
reads a word it has never seen the way similar words are said. The common words it still gets wrong
("is", "as", "yeah") are listed in data/english.json with the dictionary's sounds.

It also sees up to six letters of the words on either side. The file format allows several
languages; `LetterModel.languages` lists what the loaded model knows.
"""

from __future__ import annotations

import functools
import json
import threading
import unicodedata
from importlib import resources
from typing import Sequence

import numpy as np

from . import models

EDGE = "<b>"  # stands between a word and its context
BATCH = 64  # words read at once
THREADS = 2  # of the shared session, which runs beside the speech model. Set before first use.


@functools.lru_cache(maxsize=None)
def _tables() -> dict:
    return json.loads(resources.files("ciada").joinpath("data/letters.json").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=None)
def _misread() -> dict:
    """Common English words the model reads wrong, with their sounds."""
    return json.loads(resources.files("ciada").joinpath("data/english.json").read_text(encoding="utf-8"))


def languages() -> tuple[str, ...]:
    return tuple(sorted(_tables()["languages"]))


def letters(word: str, apostrophe: bool = False) -> list[str]:
    """The letters of a word as the model sees them: lower case, Korean syllables split into their parts,
    everything that is not a letter or a mark on one dropped. With `apostrophe`, one inside the word
    is kept as a letter (we're is not were)."""
    s = unicodedata.normalize("NFC", str(word).lower())
    s = "".join(unicodedata.normalize("NFD", c) if 0xAC00 <= ord(c) <= 0xD7A3 else c for c in s)
    if apostrophe:
        s = s.replace("’", "'").strip("'")
    return [c for c in s if unicodedata.category(c)[0] in "LM" or (apostrophe and c == "'")]


_TWO = {"ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "đ": "d", "ł": "l", "ð": "th", "þ": "th", "ı": "i"}


def _plainer(spelled: list[str], known) -> list[str]:
    """The word in letters the model was taught: é as e, ß as ss. A letter of another script is dropped."""
    out: list[str] = []
    for c in spelled:
        out += [c] if c in known else [x for x in _TWO.get(c) or unicodedata.normalize("NFD", c)[0] if x in known]
    return out


class LetterModel:
    def __init__(self, path: str | None = None):
        self._session = models.session(path or models.path("letters"), THREADS)
        t = _tables()
        self._letter, self._language = t["letters"], t["languages"]
        self._outputs = [list(o) for o in t["outputs"]]
        self._silent = self._outputs.index([])
        self._context, self._keep = int(t["context"]), float(t["keep_line"])

    @property
    def languages(self) -> tuple[str, ...]:
        return tuple(sorted(self._language))

    def read(self, words: Sequence[str], language: str) -> list[list[str] | None]:
        """The sounds of each word of a sentence; None for a word without letters it knows."""
        code = language if language in self._language else language.split("-")[0].lower()
        if code not in self._language:
            raise ValueError(f"the letter model does not know {language!r}; it knows {', '.join(self.languages)}")
        spelled = [_plainer(letters(w, "'" in self._letter), self._letter) for w in words]
        real = [k for k, s in enumerate(spelled) if s]
        out: list[list[str] | None] = [None] * len(words)
        if not real:
            return out
        rows, own = [], []
        for i, k in enumerate(real):
            before = spelled[real[i - 1]][-self._context :] if i and self._context else []
            after = spelled[real[i + 1]][: self._context] if i + 1 < len(real) else []
            rows.append(before + [EDGE] + spelled[k] + [EDGE] + after)
            own.append((len(before) + 1, len(before) + 1 + len(spelled[k])))
        for (i, k), lp in zip(enumerate(real), self._log_probs(rows, self._language[code])):
            sounds: list[str] = []
            for q in lp[slice(*own[i])]:
                o = int(q.argmax())
                if o == self._silent and np.exp(q[o]) < self._keep:  # a letter is silent only when the model is fairly sure
                    q = q.copy()
                    q[o] = -np.inf
                    o = int(q.argmax())
                sounds += self._outputs[o]
            known = _misread().get("".join(spelled[k])) if code == "en" else None
            out[k] = known.split() if known else sounds or ["ə"]
        return out

    def _log_probs(self, rows: list[list[str]], language: int) -> list[np.ndarray]:
        """For every row of letters its [letters, outputs] log probabilities.

        Only rows of the same length are read together: the network also hears the padding that a shorter
        one would need, and a word would then be read by what else is in the text."""
        out: list = [None] * len(rows)
        by_length: dict[int, list[int]] = {}
        for i, row in enumerate(rows):
            by_length.setdefault(len(row), []).append(i)
        for group in by_length.values():
            for a in range(0, len(group), BATCH):
                part = group[a : a + BATCH]
                x = np.array([[self._letter.get(c, 0) for c in rows[i]] for i in part], np.int64)
                for i, lp in zip(part, self._session.run(None, {"letters": x, "language": np.full(len(part), language, np.int64)})[0]):
                    out[i] = lp
        return out


_MODEL: LetterModel | None = None
_LOCK = threading.Lock()


def default() -> LetterModel:
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            _MODEL = LetterModel()
    return _MODEL
