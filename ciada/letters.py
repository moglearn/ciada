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
BATCH = 4  # words read at once: the processor is then as busy as it gets, and few of them are padded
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
        for k, lp in zip(real, self._log_probs(rows, own, self._language[code])):
            sounds: list[str] = []
            written = letters(words[k], "'" in self._letter)
            taught = code != "en" or "é" not in written or len(written) != len(spelled[k])
            for j, q in enumerate(lp):
                if not taught and "é" in (written[j], written[j - 1] if j == len(lp) - 1 and written[j] == "e" else ""):
                    if written[j] == "é":  # résumé, fiancée: the accent is there to say it, after a consonant that the network left for here (soufflé)
                        sounds += [x for x in self._outputs[int(q.argmax())] if x[0] not in "aeiouæɑɒɔəɚɛɜɝɪʊʌy"] + ["e", "ɪ"]
                    continue
                o = int(q.argmax())
                if o == self._silent and np.exp(q[o]) < self._keep:  # a letter is silent only when the model is fairly sure
                    q = q.copy()
                    q[o] = -np.inf
                    o = int(q.argmax())
                sounds += self._outputs[o]
            known = _misread().get("".join(spelled[k])) if code == "en" else None
            if known and not (taught or known.endswith("e ɪ")):  # exposé is not expose, café is cafe
                known = None
            out[k] = known.split() if known else sounds or ["ə"]
        return out

    def _log_probs(self, rows: list[list[str]], own: list[tuple[int, int]], language: int) -> list[np.ndarray]:
        """For every row of letters the [letters, outputs] log probabilities of its `own` ones, from one place up to another.

        Rows of about the same length are read together. The network is told how long each is, so
        that a word is not read by what else is in the text."""
        out: list = [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: (len(rows[i]), own[i]))
        for a in range(0, len(order), BATCH):
            part = order[a : a + BATCH]
            first, last = min(own[i][0] for i in part), max(own[i][1] for i in part)
            length = np.array([len(rows[i]) for i in part], np.int32)
            x = np.zeros((len(part), length.max()), np.int64)
            for line, i in zip(x, part):
                line[: len(rows[i])] = [self._letter.get(c, 0) for c in rows[i]]
            feed = {"letters": x, "language": np.full(len(part), language, np.int64), "length": length}
            feed |= {"first": np.array([first], np.int64), "last": np.array([last], np.int64)}
            for i, lp in zip(part, self._session.run(None, feed)[0]):
                out[i] = lp[own[i][0] - first : own[i][1] - first]
        return out


_MODEL: LetterModel | None = None
_LOCK = threading.Lock()


def default() -> LetterModel:
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            _MODEL = LetterModel()
    return _MODEL
