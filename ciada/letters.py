"""The letter model: spelling to sounds for languages without a rule reader.

A small network reads a word letter by letter, with the six letters before and after it as
context, and says for each letter which sounds it stands for: none, one, or a few. It was never
shown a pronunciation dictionary. It learned from recordings and their text alone, by matching
the letters of each sentence to the sounds the speech model heard in it.

It is used where spelling is too irregular for a table of rules (English), and it knows the
letters of the languages in `LetterModel.languages`.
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


@functools.lru_cache(maxsize=None)
def _tables() -> dict:
    return json.loads(resources.files("ciada").joinpath("data/letters.json").read_text(encoding="utf-8"))


def LANGUAGES() -> tuple[str, ...]:
    return tuple(sorted(_tables()["languages"]))


def letters(word: str) -> list[str]:
    """The letters of a word as the model sees them: lower case, Korean syllables split into their parts,
    everything that is not a letter or a mark on one dropped."""
    s = unicodedata.normalize("NFC", str(word).lower())
    s = "".join(unicodedata.normalize("NFD", c) if 0xAC00 <= ord(c) <= 0xD7A3 else c for c in s)
    return [c for c in s if unicodedata.category(c)[0] in "LM"]


class LetterModel:
    def __init__(self, path: str | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = 1
        self._session = ort.InferenceSession(path or models.path("letters"), so, providers=["CPUExecutionProvider"])
        t = _tables()
        self._letter, self._language = t["letters"], t["languages"]
        self._outputs = [list(o) for o in t["outputs"]]
        self._silent = self._outputs.index([])
        self._context, self._keep = int(t["context"]), float(t["keep_line"])

    @property
    def languages(self) -> tuple[str, ...]:
        return tuple(sorted(self._language))

    def read(self, words: Sequence[str], language: str) -> list[list[str] | None]:
        """The sounds of each word of a sentence; None for a word without letters."""
        code = language if language in self._language else language.split("-")[0].lower()
        if code not in self._language:
            raise ValueError(f"the letter model does not know {language!r}; it knows {', '.join(self.languages)}")
        spelled = [letters(w) for w in words]
        real = [k for k, s in enumerate(spelled) if s]
        out: list[list[str] | None] = [None] * len(words)
        if not real:
            return out
        rows, own = [], []
        for i, k in enumerate(real):
            before = spelled[real[i - 1]][-self._context :] if i else []
            after = spelled[real[i + 1]][: self._context] if i + 1 < len(real) else []
            rows.append(before + [EDGE] + spelled[k] + [EDGE] + after)
            own.append((len(before) + 1, len(before) + 1 + len(spelled[k])))
        x = np.zeros((len(rows), max(map(len, rows))), np.int64)
        for i, row in enumerate(rows):
            x[i, : len(row)] = [self._letter.get(c, 0) for c in row]
        lp = self._session.run(None, {"letters": x, "language": np.full(len(rows), self._language[code], np.int64)})[0]
        for i, k in enumerate(real):
            sounds: list[str] = []
            for j in range(*own[i]):
                q = lp[i, j]
                o = int(q.argmax())
                if o == self._silent and np.exp(q[o]) < self._keep:  # a letter is silent only when the model is fairly sure
                    q = q.copy()
                    q[o] = -np.inf
                    o = int(q.argmax())
                sounds += self._outputs[o]
            out[k] = sounds or ["ə"]
        return out


_MODEL: LetterModel | None = None
_LOCK = threading.Lock()


def default() -> LetterModel:
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            _MODEL = LetterModel()
    return _MODEL
