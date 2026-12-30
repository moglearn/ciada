"""Which of what was heard so far belongs to the text, while the audio is still arriving.

The search lays the words of the text down over whatever it is given, so it has to be told where
the reader is not reading: a false start, a remark, another voice, talk that goes on after the
last word. As for whole recordings (`long`), the sounds of the speech model's quick read are
matched to those of the text. Here the text may stop anywhere, for the rest may still come, and
between two words, or before the first and after the last, any number of sounds may be left out at
one fixed price. So a few misheard sounds stay part of their words, and a stretch of other speech
does not. Words of the text may be left out at such a price too, because readers skip some, and
where both happen in one place a word was read another way than it was written.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np

# A voice reading the text is worth 0.3 to 0.7 a sound at these prices and never less than 0.1 over twenty sounds,
# other speech -0.2 to -0.4 (ten languages). At milder ones other speech finds enough chance likenesses to pass.
UNLIKE = -1.0  # what two sounds that have nothing in common are worth; the same sound is worth 1
FEATURE = 1.0  # what one feature between them takes off
MISSED = 1.0  # price of a sound that only one side has
ASIDE = 4.0  # price of a stretch of other speech, however long
LEFT_OUT, FAR, FARTHEST = 6.0, 0.1, 60  # price of words of the text that were not read, and for each sound of them up to so many: readers seldom skip far ahead
AFTER_ALL = 1.5  # the same once the text is over: there is nothing left that the sounds could belong to
ANOTHER_WAY = 2  # sounds heard for each one written, up to which speech in the place of words left out is those words
FOUND = 4.0  # what the words after such a stretch must be worth before it is taken for one


class Followed(NamedTuple):
    word: list[int]  # for each sound heard the word it was matched to, -1 if to none
    worth: list[float]  # for each word: what the match of its sounds is worth
    asides: list[tuple[int, int, int]]  # (first, end, word): sounds first to end are not in the text, which goes on with this word
    left_out: list[tuple[int, int]]  # (first, end): these words were not read, or read another way
    skipped: list[tuple[int, int]]  # those of them that have no speech in their place
    reached: int  # words begun


def follow(heard: Sequence[int], words: Sequence[Sequence[int]], table: np.ndarray, whole: bool = True, aside_price: float = ASIDE) -> Followed:
    """heard: the units of the sounds heard. words: those of each word still to come.
    whole: whether these are all the words that are left, so that the text can be over.
    aside_price: what a stretch of other speech costs; infinity when there is none."""
    if not words:
        return Followed([-1] * len(heard), [], [], [], [], 0)
    text = np.array([u for w in words for u in w], int)
    of = [i for i, w in enumerate(words) for _ in w]
    n, K = len(heard), len(text)
    edge = np.zeros(K + 1, bool)
    edge[np.cumsum([0] + [len(w) for w in words])] = True
    price = np.where(edge, aside_price, np.inf)
    if whole and aside_price < np.inf:
        price[K] = AFTER_ALL
    J = MISSED * np.arange(K + 1)
    ends = np.flatnonzero(edge)

    def passed_over(row: np.ndarray) -> np.ndarray:
        """The row when sounds of the text are missed one by one, or whole words of it at once."""
        row = np.maximum.accumulate(row + J) - J
        far, near = np.maximum.accumulate(row[ends])[:-1] - FAR * FARTHEST, np.maximum.accumulate(row[ends] + FAR * ends)[:-1] - FAR * ends[1:]
        row[ends[1:]] = np.maximum(row[ends[1:]], np.maximum(far, near) - LEFT_OUT)
        return np.maximum.accumulate(row + J) - J

    best = np.empty((n + 1, K + 1))  # of the first i sounds heard and the first j of the text
    aside = np.full((n + 1, K + 1), -np.inf)  # ... where sound i is in a stretch of other speech
    start = np.full(K + 1, -np.inf)
    start[0] = 0.0
    best[0] = passed_over(start)
    for i, u in enumerate(heard, 1):
        like = np.maximum(1.0 - FEATURE * np.abs(table[text] - table[u]).sum(1), UNLIKE)
        aside[i] = np.maximum(aside[i - 1], best[i - 1] - price)
        row = np.maximum(best[i - 1] - MISSED, aside[i])
        row[1:] = np.maximum(row[1:], best[i - 1, :-1] + like)
        best[i] = passed_over(row)
    word, worth, asides, left = [-1] * n, [0.0] * len(words), [], []
    i, j = n, int(best[n].argmax())
    reached = of[j - 1] + 1 if j else 0
    while i or j:
        here = best[i, j]
        if i and here <= aside[i, j] + 1e-9:
            end = i
            while aside[i, j] <= aside[i - 1, j] + 1e-9:
                i -= 1
            i -= 1
            asides.append((i, end, of[j] if j < K else len(words)))
        elif j and here <= best[i, j - 1] - MISSED + 1e-9:
            j -= 1
            worth[of[j]] -= MISSED
        elif edge[j] and j and len(at := ends[(ends < j) & (best[i, ends] - LEFT_OUT - FAR * np.minimum(j - ends, FARTHEST) >= here - 1e-9)]):
            left.append((i, of[at[-1]], of[j - 1] + 1))
            j = int(at[-1])
            worth[of[j]] += here - best[i, j]
        elif i and here <= best[i - 1, j] - MISSED + 1e-9:
            i -= 1
            worth[of[max(j - 1, 0)]] -= MISSED
        else:
            i, j = i - 1, j - 1
            word[i] = of[j]
            worth[of[j]] += here - best[i, j]
    sounds = np.cumsum([0] + [len(w) for w in words])
    skipped = []
    for at, w0, w1 in left[::-1]:  # was as much said as was left out? Then it was these words, only not as they are written
        instead = [x for x in asides if x[0] <= at <= x[1] and x[2] in (w0, w1)]
        their_own = [x for x in instead if x[1] - x[0] <= ANOTHER_WAY * (sounds[w1] - sounds[w0]) + 3]
        asides = [x for x in asides if x not in their_own]
        if not their_own:
            skipped.append((w0, w1))
    return Followed(word, worth, asides[::-1], [x[1:] for x in left[::-1]], skipped, reached)
