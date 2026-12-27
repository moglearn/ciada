"""Speech that the text does not have: an "um", a word said twice, a remark.

This is the check for words never said turned round (see `check`). The speech model's quick read of
the audio is matched to the sounds of the text, and what it heard with no partner there is put into
the text as a word of its own. The exact search then says how much better the text fits with it: a
sound or two misheard inside a word gain little and get no time of their own, speech that is really
there gains a lot. Hesitations are often not in the quick read, so a few of them are tried wherever
two words stand apart.

On 672 practice texts with words taken out (read speech in ten languages and
English conversation) this found nine in ten of the pieces with six or more sounds, six in ten of
the "um"s and "uh"s, and a third of the pieces with one or two sounds. Where nothing had been taken
out it reported three or four pieces in 1,000 words. Some of those are things that were really said
and that the transcript does not have.
"""

from __future__ import annotations

import functools
from typing import NamedTuple, Sequence

import numpy as np

from . import search
from .long import heard as quick_read
from .network import Heard, Network
from .sounds import symbol, unit_table, units
from .speech import FIRST_FRAME, FRAME, STEP

WORTH = 37.0  # what putting it in must add to how well the text fits, with PER_SECOND for each second it lasts
HESITATION_WORTH = 30.0  # the same for the hesitations, which are few and so are seldom found by chance
PER_SECOND, LONGEST = 40.0, 0.5
SHORTEST = 0.1  # seconds it must last
SILENT = 0.5  # a gap where the speech model gives silence at least this much in every row has no hesitation
APART = 0.12  # seconds between two words where a hesitation is looked for
HESITATIONS = (("ʌ",), ("ʌ", "m"), ("ə",), ("m",))
WORDS = 3  # on either side, that are searched again with each candidate
ROUNDS = 3  # times the whole text is searched again with what was found


class Insertion(NamedTuple):
    place: int  # it stands before this word of the text
    sounds: list[str]


@functools.lru_cache(maxsize=1)
def _unlike() -> np.ndarray:
    """What it costs to take one unit for another: 0 for the same, up to 1.6."""
    t = unit_table()
    return np.minimum(np.abs(t[:, None] - t[None]).sum(axis=2) / 4, 1.6)


def _partners(a: Sequence[int], b: Sequence[int]) -> tuple[np.ndarray, float]:
    """-> (for every item of a its place in b on a cheapest edit path, or -1; what that path costs)."""
    n, m = len(a), len(b)
    out = np.full(n, -1)
    if not n or not m:
        return out, float(max(n, m))
    cost = _unlike()[np.ix_(a, b)]
    J = np.arange(m + 1)
    D = np.empty((n + 1, m + 1))
    D[0] = J
    for i in range(1, n + 1):
        row = np.minimum(D[i - 1, :-1] + cost[i - 1], D[i - 1, 1:] + 1)
        D[i] = np.minimum.accumulate(np.concatenate([[i], row]) - J) + J
    i, j = n, m
    while i and j:
        if abs(D[i, j] - D[i - 1, j - 1] - cost[i - 1, j - 1]) < 1e-9:
            i, j = i - 1, j - 1
            out[i] = j
        elif abs(D[i, j] - D[i - 1, j] - 1) < 1e-9:
            i -= 1
        else:
            j -= 1
    return out, float(D[n, m])


def _candidates(read, word_sounds, start, end) -> set[tuple[int, int, int]]:
    """(place among the words, first, end) in the quick read: runs of sounds with no partner in the text, and all that lies between two words."""
    if not read:
        return set()
    n = len(word_sounds)
    text = [(u, w) for w, sounds in enumerate(word_sounds) for s in sounds for u in units(s)]
    partner, _ = _partners([r[0] for r in read], [u for u, _ in text])
    of_word = [text[p][1] if p >= 0 else None for p in partner]
    out, i = set(), 0
    while i < len(read):
        if of_word[i] is not None:
            i += 1
            continue
        j = i
        while j < len(read) and of_word[j] is None:
            j += 1
        before = next((w for w in reversed(of_word[:i]) if w is not None), -1)
        after = next((w for w in of_word[j:] if w is not None), n)
        out |= {(k, i, j) for k in (max(before, 0), min(before + 1, n), after)}
        i = j
    first = np.array([FRAME * r[1] + FIRST_FRAME for r in read])
    last = np.array([FRAME * r[2] + FIRST_FRAME for r in read])
    for k in range(n + 1):
        inside = np.flatnonzero((first >= (end[k - 1] - 0.02 if k else -1)) & (last <= (start[k] if k < n else np.inf)))
        if len(inside):
            out.add((k, int(inside[0]), int(inside[-1]) + 1))
    return out


def find(net: Network, heard: Heard, log_probs: np.ndarray, word_sounds: Sequence[Sequence[str]], start: np.ndarray, end: np.ndarray, put_in: Sequence[bool]) -> list[Insertion]:
    """What should be put into this text, whose words were placed at start to end (seconds); no two at one place.

    put_in: which of the words were put in before; nothing is looked for right beside them."""
    n, seconds = len(word_sounds), heard.steps * STEP
    read = [r for r in quick_read(log_probs) if symbol(r[0]) is not None]
    silence = log_probs[:, 0]
    alone: dict[tuple, float] = {}

    def worth(k: int, sounds: list[str], t0: float, t1: float, needed: float) -> float:
        """How much better the words around place k fit with these sounds between them, which were heard from t0 to t1; 0 when that is not what is `needed`."""
        a, b = max(0, k - WORDS), min(n, k + WORDS)
        lo = (end[a - 1] + start[a]) / 2 if a else 0.0
        hi = (end[b - 1] + start[b]) / 2 if b < n else seconds
        s0, s1 = int(max(min(lo, t0 - 0.02), 0.0) / STEP), int(np.ceil(max(hi, t1 + 0.02) / STEP))
        part = heard.part(s0, s1)
        if (a, b, s0, s1) not in alone:
            flat = search.flat(word_sounds[a:b])
            alone[a, b, s0, s1] = search.total(net.pairs(part, *flat), flat[1])
        flat = search.flat([*word_sounds[a:k], sounds, *word_sounds[k:b]])
        scores = net.pairs(part, *flat)
        gain = search.total(scores, flat[1]) - alone[a, b, s0, s1]
        if alone[a, b, s0, s1] < search.NEG / 2 or gain <= needed - PER_SECOND * LONGEST:
            return 0.0
        path = search.decode(scores, flat[1])
        if path is None:
            return 0.0
        at = flat[1].index(k - a)
        lasts = float(path.end[at + len(sounds) - 1] - path.start[at])
        gain += PER_SECOND * min(lasts, LONGEST)
        return gain if lasts >= SHORTEST and gain > needed else 0.0

    good: list[tuple[float, int, list[str], float, float]] = []
    beside = lambda k: any(put_in[max(k - 1, 0) : k + 1])
    for k, i, j in sorted(_candidates(read, word_sounds, start, end)):
        if beside(k):
            continue
        t0, t1 = FRAME * read[i][1] + FIRST_FRAME, FRAME * read[j - 1][2] + FIRST_FRAME
        sounds = [symbol(r[0]) for r in read[i:j]]
        if w := worth(k, sounds, t0, t1, WORTH):
            good.append((w - WORTH, k, sounds, t0, t1))
    for k in range(n + 1):
        t0, t1 = end[k - 1] if k else 0.0, start[k] if k < n else seconds
        if t1 - t0 < APART or beside(k):
            continue
        rows = silence[max(0, int((t0 - FIRST_FRAME) / FRAME)) : int((t1 - FIRST_FRAME) / FRAME) + 1]
        if (rows >= np.log(SILENT)).all():
            continue
        for sounds in HESITATIONS:
            if w := worth(k, list(sounds), t0, t1, HESITATION_WORTH):
                good.append((w - HESITATION_WORTH, k, list(sounds), t0, t1))
    taken: list[tuple[float, int, list[str], float, float]] = []
    for g in sorted(good, key=lambda g: -g[0]):
        if all(g[1] != t[1] and (g[4] <= t[3] or g[3] >= t[4]) for t in taken):
            taken.append(g)
    return sorted((Insertion(k, sounds) for _, k, sounds, _, _ in taken), key=lambda x: x.place)
