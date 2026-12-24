"""Sounds as the aligner sees them.

A sound is an IPA string. The aligner never looks it up in a list of known sounds: it reads a
description built from the symbols in it (place, manner, voicing and so on, plus marks such as
length or aspiration), so a sound it never met in training still has a description.
"""

from __future__ import annotations

import functools
import unicodedata
from importlib import resources

import numpy as np

MARKS = ("ː", "ʰ", "ʼ", "ʷ", "ʲ", "ˠ", "ˤ", "̃", "̩", "̥", "̚", "˞", "̪")
SAME = {
    "ɡ": "g", "ɚ": "ə˞", "ɝ": "ɜ˞", "ʦ": "ts", "ʣ": "dz", "ʧ": "tʃ", "ʤ": "dʒ", "ʨ": "tɕ", "ʥ": "dʑ",
    "ɫ": "l", "ʱ": "ʰ", "’": "ʼ", "ɧ": "ʃ", "ʩ": "s", "ʪ": "s", "ʫ": "z", "ʞ": "k", "ɺ": "ɾ", "ʄ": "ɟ",
    "ʇ": "ǀ", "ʗ": "ǃ", "ʖ": "ǁ", "ᵐ": "m", "ⁿ": "n", "ᵑ": "ŋ", "ȵ": "ɲ",
}  # fmt: skip


@functools.lru_cache(maxsize=None)
def _tables() -> tuple[tuple[str, ...], dict[str, int], np.ndarray]:
    data = resources.files("ciada").joinpath("data")
    tokens = tuple(line.split()[0] for line in data.joinpath("tokens.txt").read_text(encoding="utf-8").splitlines() if line.strip())
    with data.joinpath("token_table.npz").open("rb") as f:
        table = np.load(f)["table"].astype(np.float32)
    return tokens, {t: i for i, t in enumerate(tokens)}, table


def _is_sound(unit: int) -> bool:
    """Whether an output column is a sound: the table's first feature marks silence and the like, its last but one the marks that belong to a letter (length, aspiration)."""
    row = _tables()[2][unit]
    return row[0] == 0 and row[-2] == 0


def _spell(ipa: str) -> tuple[str, list[int]]:
    ids = _tables()[1]
    d = "".join(SAME.get(c, c) for c in unicodedata.normalize("NFD", ipa))
    base = [ids[c] for c in d if c in ids and _is_sound(ids[c])]
    nfc = unicodedata.normalize("NFC", d)
    if not base and "ç" in nfc:
        base = [ids["ç"]]
    elif base and nfc.startswith("ç"):
        base[0] = ids["ç"]
    return d, base


@functools.lru_cache(maxsize=8192)
def units(ipa: str) -> tuple[int, ...]:
    """The columns of the speech model's output that spell this sound (empty when it has none)."""
    return tuple(_spell(ipa)[1])


@functools.lru_cache(maxsize=8192)
def describe(ipa: str | None) -> np.ndarray:
    """The description the aligner reads for a sound; None is a pause."""
    table = _tables()[2]
    k = table.shape[1]
    f = np.zeros(3 * k + len(MARKS) + 3, np.float32)
    if ipa is None:
        f[-1] = 1
        return f
    d, base = _spell(ipa)
    if not base:
        f[-2] = 1  # a sound with no known symbol in it
        return f
    f[:k], f[k : 2 * k], f[2 * k : 3 * k] = table[base[0]], table[base[-1]], table[base].mean(0)
    for i, m in enumerate(MARKS):
        f[3 * k + i] = float(m in d)
    f[-3] = float(len(base) > 1)
    return f


def unit_table() -> np.ndarray:
    """One row of features (place, manner, voicing, height and so on) per output column of the speech model."""
    return _tables()[2]


def symbol(unit: int) -> str | None:
    """The IPA symbol of an output column, or None for the columns that are not sounds."""
    tokens = _tables()[0]
    return tokens[unit] if 0 <= unit < len(tokens) and _is_sound(unit) else None
