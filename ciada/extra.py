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
from typing import Callable, NamedTuple, Sequence

import numpy as np

from . import search
from .long import heard as quick_read
from .network import Heard, Scores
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

Score = Callable[[Sequence[str | None], Sequence[int], slice | None], Scores]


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


class _Trial(NamedTuple):
    place: int
    sounds: list[str]
    start: float  # when they were heard, in seconds
    end: float
    needed: float


def find(score: Score, heard: Heard, log_probs: np.ndarray, word_sounds: Sequence[Sequence[str]], start: np.ndarray, end: np.ndarray, put_in: Sequence[bool]) -> list[Insertion]:
    """What should be put into this text, whose words were placed at start to end (seconds); no two at one place.

    score(sounds, word, part): the networks' scores of a text on this audio, or on a part of it.
    put_in: which of the words were put in before; nothing is looked for right beside them."""
    n = len(word_sounds)
    read = [r for r in quick_read(log_probs) if symbol(r[0]) is not None]
    silence = log_probs[:, 0]
    trials = []
    for k, i, j in sorted(_candidates(read, word_sounds, start, end)):
        t0, t1 = FRAME * read[i][1] + FIRST_FRAME, FRAME * read[j - 1][2] + FIRST_FRAME
        trials.append(_Trial(k, [symbol(r[0]) for r in read[i:j]], t0, t1, WORTH))
    for k in range(n + 1):
        t0, t1 = end[k - 1] if k else 0.0, start[k] if k < n else heard.steps * STEP
        if t1 - t0 < APART:
            continue
        rows = silence[max(0, int((t0 - FIRST_FRAME) / FRAME)) : int((t1 - FIRST_FRAME) / FRAME) + 1]
        if not (rows >= np.log(SILENT)).all():
            trials += [_Trial(k, list(sounds), t0, t1, HESITATION_WORTH) for sounds in HESITATIONS]
    trials = [t for t in trials if not any(put_in[max(t.place - 1, 0) : t.place + 1])]
    if not trials:
        return []
    good = [(w - t.needed, t) for t, w in zip(trials, _worth(score, heard, word_sounds, start, end, trials)) if w > t.needed]
    taken: list[_Trial] = []
    for _, t in sorted(good, key=lambda g: -g[0]):
        if all(t.place != x.place and (t.end <= x.start or t.start >= x.end) for x in taken):
            taken.append(t)
    return sorted((Insertion(t.place, t.sounds) for t in taken), key=lambda x: x.place)


def _worth(score: Score, heard: Heard, word_sounds, start, end, trials: list[_Trial]) -> list[float]:
    """How much better the words around each place fit with these sounds between them; 0 when they get too little time.

    A score depends on the sound itself, two before it and one after it. So with new sounds in the text only the
    scores next to them are new, and all others are those of the whole text."""
    n, (sounds, word) = len(word_sounds), search.flat(word_sounds)
    whole = score(sounds, word, None)
    begins = [0, *np.cumsum([len(w) for w in word_sounds]).tolist()]
    first = set(begins)
    windows: dict[tuple[int, int, int, int], list[int]] = {}
    for i, t in enumerate(trials):
        a, b = max(0, t.place - WORDS), min(n, t.place + WORDS)
        lo = (end[a - 1] + start[a]) / 2 if a else 0.0
        hi = (end[b - 1] + start[b]) / 2 if b < n else heard.steps * STEP
        s0, s1 = int(max(min(lo, t.start - 0.02), 0.0) / STEP), int(np.ceil(max(hi, t.end + 0.02) / STEP))
        windows.setdefault((a, b, s0, s1), []).append(i)
    out = [0.0] * len(trials)
    for (a, b, s0, s1), here in windows.items():
        A, B = begins[a], begins[b]
        alone = search.total(_rows(whole, A, B, s0, s1), word[A:B])
        if alone < search.NEG / 2:
            continue
        # the new sounds of every trial with three sounds of the text on either side, side by side
        row: list[str | None] = []
        starts: list[bool] = []
        for i in here:
            c = begins[trials[i].place]
            for k in (c - 3, c - 2, c - 1):
                row.append(sounds[k] if k >= 0 else None)
                starts.append(k < 0 or k in first)
            row += trials[i].sounds
            starts += [True] + [False] * (len(trials[i].sounds) - 1)
            for k in (c, c + 1, c + 2):
                row.append(sounds[k] if k < len(sounds) else None)
                starts.append(k >= len(sounds) or k in first)
        beside = score(row, np.cumsum(starts).tolist(), slice(s0, s1))
        at = 0
        for i in here:
            t = trials[i]
            c, m = begins[t.place], len(t.sounds)
            left, right = max(c - 1, A), min(c + 2, B)  # the scores of the text on either side of the new ones
            new = _rows(beside, at + 3 + left - c, at + 3 + m + right - c, 0, s1 - s0)
            before, after = _rows(whole, A, left, s0, s1), _rows(whole, right, B, s0, s1)
            last = right < c + 2  # the pause after the last sound of the window is next to the new sounds too
            joined = Scores(
                np.concatenate([before.change, new.change, after.change]),
                np.concatenate([before.to_pause[:-1], new.to_pause[: None if last else -1], after.to_pause[1 if last else 0 :]]),
                np.concatenate([before.from_pause, new.from_pause, after.from_pause]),
                before.pause,
            )
            at += m + 6
            k = t.place - a
            text = [w - a for w in word[A:c]] + [k] * m + [w - a + 1 for w in word[c:B]]
            gain = search.total(joined, text) - alone
            if gain <= t.needed - PER_SECOND * LONGEST or (path := search.decode(joined, text)) is None:
                continue
            lasts = float(path.end[c - A + m - 1] - path.start[c - A])
            if lasts >= SHORTEST:
                out[i] = gain + PER_SECOND * min(lasts, LONGEST)
    return out


def _rows(s: Scores, a: int, b: int, s0: int, s1: int) -> Scores:
    """The scores of the sounds from a to b on the steps from s0 to s1."""
    return Scores(s.change[a:b, s0:s1], s.to_pause[a : b + 1, s0:s1], s.from_pause[a:b, s0:s1], s.pause[s0:s1])
