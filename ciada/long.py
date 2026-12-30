"""Long recordings, and transcripts that do not quite match them.

The exact search cannot hold an hour of audio, and it has no way to say "this passage was never
read" or "there is speech here your text does not have". So a long recording is first lined up
roughly, using nothing but the speech model's own quick read of it:

1. The sounds it heard are matched to the sounds of the text. Runs of sounds that occur once on
   each side anchor the rest, so the cost does not grow with the square of the length. Where a
   long stretch has none, because its content is repeated or poorly recognized, the order of the
   text decides: the anchors are the most short runs that both sides have in the same order. What
   lies between two anchors is matched exactly.
2. Sounds that the recording shows to be one sound written two ways are merged, and the match is
   made again.
3. A stretch where little matches is weighed. If the text has more sounds there than the audio,
   a passage was never said. If the audio has more, there is speech the text does not cover. If
   both have about as much, the stretch was just poorly recognized, and nothing is flagged.
4. The exact model places each never-said passage (`refine`), and can overrule it.
5. What remains is cut at pauses into pieces of about 15 s for the exact search.
"""

from __future__ import annotations

import bisect
import collections
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Sequence

import numpy as np

from .speech import FIRST_FRAME, FIRST_SOUND, FRAME

MIN_SOUNDS = 12  # a flagged passage has at least this many sounds more than the other side
MIN_EXTRA = 2.0  # seconds of speech before it is reported as not covered
WEAK = 0.5  # under this share of matched sounds, unmatched speech is not reported
NEARBY = 0.3  # nor where less than this share is matched in the speech on either side of it
LONG_EXTRA = 10.0  # seconds it must last where that share is under WEAK
UNMATCHED_WORDS, UNMATCHED_WORD = 0.3, 0.2  # a stretch of the text is looked at where less than this share is matched over five words, and in the words at its ends
UNMATCHED_HEARD, HEARD_SPAN = 0.25, 21  # a stretch of what was heard, where less than this share is matched over so many sounds
BESIDE = 300  # sounds on either side that tell how well the voice is recognized
FOREIGN = 36  # ... but not those in other unmatched stretches of so many sounds
RUN, SHORT_RUN = 8, 3  # sounds in a run that occurs once on each side, and in one that need not
BACKED, NEAR = 4, 300  # an anchor counts when so many others lie within so many sounds of it on both sides
SMALL_TABLE = 8_000_000  # a stretch whose table has up to this many cells is matched exactly
FULL_TABLE = 25_000_000  # largest gap matched by a full table
PASSED, A_SOUND = 30.0, 3.0  # what it costs to pass over words while something else is heard: at once, and for every sound of theirs. As a log probability against the best that was heard
CLEARLY = -0.5  # ... which has to be heard this clearly (mean log probability of the best): in noise nothing matches well
LARGEST = 6_000_000  # rows times sounds of such a search
EDGE_WORDS, EDGE_ROWS, EDGE_WORTH = 4, 150, 0.6  # each end of such a passage may move by so many words, heard with so many rows (3 s) of the other speech. A sound is kept when it fits so well, as a share of what the sounds beside it are worth
FIRST_WORDS = 6  # so many words are tried where such a passage reaches the start or the end of the text
INSIDE = 25  # rows (0.5 s): this far inside speech that the text does not have, no word of the text is said
SAME_TALK = 3.0  # seconds of quiet within speech that the text does not have
MISSED, MISSED_AT_ONCE = 1.0, 15.0  # speech is not reported when keeping the words out of it would cost the model so much per second, and so much in all: they were said there
IN_PLACE, MOVED, MOVED_BY, CLOSELY = 10.0, 24, 4, 5  # when that would cost more than this, the speech is looked for up to so many sounds earlier or later, first in steps, with the words kept out of all but so many rows at its ends
SHUFFLES, MORE, OWN_ORDER, AT_LEAST = 4, 16, 2.1, 4.0  # words were said after all where they fit so much better per sound than the same sounds in other orders, and so much in all: a few sounds may do so by chance. So many orders for the networks, so many for the quick read, whose gains are added up
KEEP_LINE = -2.8  # taking a passage out may cost the model at most this much per sound
PER_SOUND, OF_WORTH = 5.0, 0.5  # what a sound taken out counts for when two places for the passage are compared: so much, or this share of what the sounds beside the passage are worth, which is less where the voice is hard to make out
DENSE_SPAN, DENSE = 31, 0.35  # a solid match has at least this share matched in the sounds around it
JUMP = 20  # what passing over a long stretch costs the match, as much as so many differences
FEW = 0.3  # under this share of the shorter side matched, a match counts double
CLOSE = 40  # sounds between two solid matches that say how many sounds are heard for a written one
USUAL_PACE = 1.08
WIDEN = 150  # rows (3 s): the furthest a piece reaches for the word next to it
MAX_ROWS = 3000  # 60 s: the most audio one exact search is given, which bounds memory
FEW_WORDS = 5  # a piece with a few words in a long stretch may be this many times as long, as its table stays small
ROOM = 150  # rows (3 s) kept on either side of what matched, and SLOWLY more for each sound there that did not match
SLOWLY = 15
GAP = 250  # rows (5 s) without a sound of the text's own, between which a piece is cut in two
MOST_AT_ONCE = 1000  # sounds that a search of MAX_ROWS holds at the most, about


def heard(log_probs: np.ndarray, first: int = 1) -> list[list[int]]:
    """The speech model's quick read: [unit, first row, last row] for every sound it heard. first: the lowest unit that is a sound."""
    best = np.asarray(log_probs).argmax(axis=1)
    out: list[list[int]] = []
    for t, u in enumerate(best):
        if u >= first:
            if t and u == best[t - 1]:
                out[-1][2] = t
            else:
                out.append([int(u), t, t])
    return out


def _around(x: np.ndarray, n: int) -> np.ndarray:
    """The sum of the n values centered on each one (n odd), as many as there are in x however short it is."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    t = np.arange(len(x))
    return c[np.minimum(t + n // 2 + 1, len(x))] - c[np.maximum(t - n // 2, 0)]


def _all_said(e: np.ndarray, leap: np.ndarray) -> bool:
    """Whether the whole text fits so well that leaving it once would cost more: then no place has to be looked for (see `passed_over`)."""
    K = e.shape[1]
    x = np.full(K + 2, -1e9)  # two places in front that are never reached
    x[2:4] = e[0, :2]
    y = x.copy()
    skip = np.where(leap, 0.0, -1e9)
    for row in e[1:]:
        np.maximum(x[2:], x[1:-1], out=y[2:])
        np.maximum(y[2:], x[:-2] + skip, out=y[2:])
        y[2:] += row
        x, y = y, x
        if x.max() <= -PASSED:
            return False
    return bool(max(x[-1], x[-2]) > -PASSED)


def passed_over(log_probs: np.ndarray, text: Sequence[int], bounds: Sequence[int]) -> list[tuple[int, int, int, int]]:
    """Words that were not said while something else was: [(first row, end row, first bound, end bound)].

    The units of the text are laid over the rows. At a word's end (`bounds`: the places in the text where a word may begin or
    end) the path may leave the text, pass over any rows for nothing, and go on at the same word or at a later one."""
    text, bounds = np.asarray(text, int), np.asarray(bounds, int)
    rows, K, B = len(log_probs), 2 * len(text) + 1, len(bounds)
    symbols = np.zeros(K, int)  # a pause, a sound, a pause, a sound, ... a pause
    symbols[1::2] = text
    e = (log_probs - log_probs.max(axis=1, keepdims=True))[:, symbols].astype(float)
    leap = np.zeros(K, bool)  # from one sound straight to the next
    leap[3::2] = text[1:] != text[:-1]
    if _all_said(e, leap):
        return []
    never, price = -1e9, A_SOUND * bounds
    x, off = np.full(K, never), np.full(B, never)  # the best path in each place of the text, and outside it, to go on at each bound
    on, two = np.zeros((2, K), bool)
    how, left, by = np.zeros((rows, K), np.int8), np.full((rows + 1, B), -1, np.int32), np.zeros((rows + 1, B), bool)
    pause, sound, first = 2 * bounds, np.maximum(2 * bounds - 1, 0), np.minimum(2 * bounds + 1, K - 1)
    skip, places, least = np.where(leap, 0.0, never)[2:], np.arange(B), price + PASSED
    for t in range(rows + 1):
        at_pause, at_sound = x[pause], x[sound]
        np.greater(at_sound, at_pause, out=by[t])
        gain = (np.maximum(at_pause, at_sound) if t else np.where(bounds == 0, 0.0, never)) + price
        best = np.maximum.accumulate(gain)
        out = best - least
        better = out > off
        if better.any():
            left[t, better] = np.maximum.accumulate(np.where(gain >= best, places, 0))[better]
            np.maximum(off, out, out=off)
        if t == rows:
            break
        y = x.copy()
        if t == 0:
            y[:2] = 0.0
        np.greater(x[:-1], y[1:], out=on[1:])
        np.maximum(y[1:], x[:-1], out=y[1:])
        over = x[:-2] + skip
        np.greater(over, y[2:], out=two[2:])
        np.maximum(y[2:], over, out=y[2:])
        here = how[t]
        here[on] = 1
        here[two] = 2
        if off[-1] > -1e8 or off.max() > -1e8:
            for k in (pause, first):
                better = off > y[k]
                if better.any():
                    here[k[better]] = 3
                    y[k[better]] = off[better]
        x = np.add(y, e[t], out=y)
    k = K - 1 if x[K - 1] >= x[K - 2] else K - 2
    b = B - 1 if bounds[-1] == len(text) and off[-1] > x[k] else -1  # -1: in the text
    found, t = [], rows
    while t > 0 or b >= 0:
        if b < 0:
            t -= 1
            n = int(how[t, k])
            if n < 3:
                k -= n
                continue
            b = int(np.searchsorted(bounds, k // 2))
        end = t
        while left[t, b] < 0:
            t -= 1
        a = int(left[t, b])
        found.append((t, end, a, b))
        k, b = int(sound[a] if by[t, a] else pause[a]), -1
    return found[::-1]


def _table(a, b) -> np.ndarray:
    """Edit distance of every prefix of a against every prefix of b."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1), np.int32)
    D[0], D[:, 0] = np.arange(m + 1), np.arange(n + 1)
    bb, J = np.asarray(b), np.arange(m + 1)
    for i in range(1, n + 1):
        row = np.minimum(D[i - 1, :-1] + (bb != a[i - 1]), D[i - 1, 1:] + 1)
        D[i] = np.minimum.accumulate(np.concatenate([[i], row]) - J) + J
    return D


def _pairs(a, b) -> list[tuple[int, int]]:
    """Equal items of a and b on a best edit path."""
    if not len(a) or not len(b):
        return []
    D = _table(a, b)
    i, j, out = len(a), len(b), []
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and D[i, j] == D[i - 1, j - 1]:
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j - 1] + 1:
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def _said_in(a, b, front: bool = True, back: bool = True, earns: int = 1) -> list[tuple[int, int]]:
    """Equal items of a and b where the same thing was said, when either side may have long passages that the other lacks.

    A plain edit distance only counts what fits, wherever it lies: a sentence with minutes of other speech beside it would
    be strewn over all of it, a few chance sounds here and a few there. So a match earns something and a difference costs 1, but a
    stretch that is passed over costs JUMP at the most, and nothing at an end of the recording or the text (front, back)."""
    n, m = len(a), len(b)
    if not n or not m:
        return []
    bb, J = np.asarray(b), np.arange(m + 1)
    D = np.zeros((n + 1, m + 1), np.int32)
    if not front:
        D[0], D[:, 0] = np.minimum(J, JUMP), np.minimum(np.arange(n + 1), JUMP)
    jump = np.full(m + 1, JUMP)  # what passing over items of a costs in each column
    if back:
        jump[-1] = 0
    least = D[0].copy()
    for i in range(1, n + 1):
        row = D[i]
        row[1:] = np.minimum(D[i - 1, :-1] + 1 - (1 + earns) * (bb == a[i - 1]), np.minimum(D[i - 1, 1:] + 1, least[1:] + jump[1:]))
        row[:] = np.minimum.accumulate(row - J) + J
        row[1:] = np.minimum(row[1:], np.minimum.accumulate(row)[:-1] + (0 if back and i == n else JUMP))
        np.minimum(least, row, out=least)
    i, j, out = n, m, []
    while i > 0 and j > 0:
        here = D[i, j]
        if a[i - 1] == b[j - 1] and here == D[i - 1, j - 1] - earns:
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif a[i - 1] != b[j - 1] and here == D[i - 1, j - 1] + 1:
            i, j = i - 1, j - 1
        elif here == D[i - 1, j] + 1:
            i -= 1
        elif here == D[i, j - 1] + 1:
            j -= 1
        else:
            from_a = np.flatnonzero(D[:i, j] + jump[j] == here)
            if len(from_a):
                i = int(from_a[-1])
            else:
                j = int(np.flatnonzero(D[i, :j] + (0 if back and i == n else JUMP) == here)[-1])
    return out[::-1]


def one_gap(a, b, front: bool = False, back: bool = False) -> tuple[int, int]:
    """a is b with one stretch left out: the stretch [start, end) of b whose removal makes the rest fit a best.
    front, back: whether b begins or ends there. A stretch at such an end is likelier than one that splits a in two."""
    fore, rear = _table(a, b), _table(a[::-1], b[::-1])[::-1, ::-1]
    best_front = np.minimum.accumulate(fore, axis=1)
    cost = (best_front + rear).astype(float)
    cost[0] -= front * JUMP / 2
    cost[-1, -1] -= back * JUMP / 2
    i, end = np.unravel_index(int(cost.argmin()), cost.shape)
    start = int(np.flatnonzero(fore[i, : end + 1] == best_front[i, end])[-1])
    return start, int(end)


def _between(last: int, first: int, rows: int) -> int:
    """The row at which to cut the audio halfway between two rows of the quick read. Row r begins at
    r * FRAME but hears what is around FIRST_FRAME later, so cutting at the row itself is 35 ms too early."""
    return min(int((last + first) / 2 + FIRST_FRAME / FRAME + 0.5), rows - 1)


def _increasing(js: Sequence[int]) -> list[int]:
    """Positions of a longest increasing run of values."""
    tails: list[int] = []
    at: list[int] = []
    prev = [-1] * len(js)
    for x, j in enumerate(js):
        p = bisect.bisect_left(tails, j)
        if p == len(tails):
            tails.append(j)
            at.append(x)
        else:
            tails[p], at[p] = j, x
        prev[x] = at[p - 1] if p else -1
    out, x = [], at[-1] if at else -1
    while x >= 0:
        out.append(x)
        x = prev[x]
    return out[::-1]


def _runs(x: Sequence[int], n: int) -> list[tuple[int, ...]]:
    """Every run of n items."""
    return [tuple(x[i : i + n]) for i in range(len(x) - n + 1)]


def _once(a: Sequence[int], b: Sequence[int]) -> list[tuple[int, int]]:
    """Anchors: where a run of RUN items that occurs once in a and once in b begins, in the order of both.

    A single one can be wrong: of a passage read twice, one copy may be misheard, and the other
    then looks like the only one. So an anchor needs others beside it.
    """
    ra, rb = _runs(a, RUN), _runs(b, RUN)
    na, nb, at = collections.Counter(ra), collections.Counter(rb), {r: j for j, r in enumerate(rb)}
    found = [(i, at[r]) for i, r in enumerate(ra) if na[r] == 1 and nb[r] == 1]
    apart: list[tuple[int, int]] = []
    for x in _increasing([j for _, j in found]):
        i, j = found[x]
        if not apart or (i >= apart[-1][0] + RUN and j >= apart[-1][1] + RUN):
            apart.append((i, j))

    def backed(x: int) -> bool:
        i, j = apart[x]
        beside = apart[max(0, x - BACKED) : x] + apart[x + 1 : x + 1 + BACKED]
        return sum(abs(i - i2) <= NEAR and abs(j - j2) <= NEAR for i2, j2 in beside) >= BACKED

    return [p for x, p in enumerate(apart) if backed(x)]


def _shared(a: Sequence[int], b: Sequence[int]) -> np.ndarray:
    """For every prefix of b, how many items it shares with a in the same order (the longest common subsequence).

    A row of the table is one long number with a bit for every item of b, so a row costs a few
    operations on whole numbers (Hyyro 2004) and an hour of speech takes about a second."""
    m, items = len(b), np.asarray(b)
    order = np.argsort(items, kind="stable")
    where = {}
    for js in np.split(order, np.flatnonzero(np.diff(items[order])) + 1):
        bits = np.zeros(m, np.uint8)
        bits[js] = 1
        where[int(items[js[0]])] = int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")
    full = (1 << m) - 1
    row = full
    for x in a:
        if x in where:
            hit = row & where[x]
            row = ((row + hit) | (row - hit)) & full
    bits = np.unpackbits(np.frombuffer(row.to_bytes((m + 7) // 8, "little"), np.uint8), bitorder="little")[:m]
    return np.concatenate([[0], np.cumsum(1 - bits.astype(int))])


def _in_order(a: Sequence[int], b: Sequence[int]) -> list[tuple[int, int]]:
    """Anchors: where runs of SHORT_RUN items begin, chosen so that as many as possible stand in the order of both."""
    number: dict[tuple[int, ...], int] = {}
    ra, rb = ([number.setdefault(r, len(number)) for r in _runs(x, SHORT_RUN)] for x in (a, b))
    out, todo = [], [(0, len(ra), 0, len(rb))]
    while todo:  # a is halved, and b cut where the two halves share the most, until a table is small enough
        a0, a1, b0, b1 = todo.pop()
        if a0 == a1 or b0 == b1:
            continue
        if (a1 - a0) * (b1 - b0) <= SMALL_TABLE:
            out += [(a0 + i, b0 + j) for i, j in _pairs(ra[a0:a1], rb[b0:b1])]
            continue
        half = (a0 + a1) // 2
        shared = _shared(ra[a0:half], rb[b0:b1]) + _shared(ra[half:a1][::-1], rb[b0:b1][::-1])[::-1]
        if shared.max():
            cut = b0 + int(shared.argmax())
            todo += [(a0, half, b0, cut), (half, a1, cut, b1)]
    return sorted(out)


def _fill(a: Sequence[int], b: Sequence[int], anchors: list[tuple[int, int]], n: int, rest: Callable) -> list[tuple[int, int]]:
    """The pairs in the anchors, which are runs of n items, and those that `rest(a, b, front, back)` finds between them;
    front, back: whether these are the ends of the whole."""
    out, i0, j0 = [], 0, 0
    for i, j in [*anchors, (len(a), len(b))]:
        if i < i0 or j < j0:  # overlaps the one before
            continue
        out += [(i0 + x, j0 + y) for x, y in rest(a[i0:i], b[j0:j], i0 == j0 == 0, i == len(a) and j == len(b))]
        if i < len(a):
            out += [(i + t, j + t) for t in range(n)]
        i0, j0 = i + n, j + n
    return out


def match(a: Sequence[int], b: Sequence[int]) -> list[tuple[int, int]]:
    """Increasing list of (position in a, position in b) holding equal items.

    Anchors are only for what is too large to be matched exactly: one wrong anchor shifts
    everything between it and the next good one.
    """

    def exact(a, b, front, back):
        if len(a) * len(b) > FULL_TABLE:
            return []
        found = _said_in(a, b, front, back)
        # of a voice that is hard to make out less than half may match, and passing over everything is then the cheapest
        return found if len(found) >= FEW * min(len(a), len(b)) else _said_in(a, b, front, back, earns=2)

    def by_order(a, b, front=True, back=True):
        if len(a) * len(b) <= SMALL_TABLE:
            return exact(a, b, front, back)
        return _fill(a, b, _in_order(a, b), SHORT_RUN, lambda x, y, f, k: exact(x, y, f and front, k and back))

    return by_order(a, b) if len(a) * len(b) <= SMALL_TABLE else _fill(a, b, _once(a, b), RUN, by_order)


def written_differently(a, b, table: np.ndarray, few: float = 0.3, reach: float = 1.0) -> dict[int, int]:
    """Symbols the text uses and the speech model does not -> the symbol the model uses in their place.

    A text may write a sound with a symbol the speech model hardly ever puts out (Japanese ɯ, ɕ),
    while the model puts out a neighboring symbol the text hardly ever has (u, ʃ). Counting both
    sides shows which symbols are orphans; each orphan of the text goes to the closest orphan of
    the model, if one is close enough in place, manner and voicing.
    """
    ca, cb = collections.Counter(a), collections.Counter(b)
    spare = [u for u, n in ca.items() if n >= 5 and cb[u] < few * n and 0 <= u < len(table)]
    out: dict[int, int] = {}
    for v, n in cb.most_common():
        if n < 5 or ca[v] >= few * n or not 0 <= v < len(table) or not spare:
            continue
        d = [(float(np.abs(table[v] - table[u]).sum()), -(ca[u] - cb[u]), u) for u in spare]
        best = min(d)
        if best[0] <= reach:
            out[v] = best[2]
    return out


def same_sound(a, b, pairs, min_count: int = 5, min_share: float = 0.3) -> dict[int, int]:
    """Items the recording shows to be one sound written two ways -> item: the item it stands with.

    Where a short unmatched stretch sits between two matches and is as long on both sides, its
    items are paired off. A pair that accounts for a good share of an item's appearances merges
    the two.
    """
    swaps: collections.Counter = collections.Counter()
    ca, cb = collections.Counter(a), collections.Counter(b)
    for (i1, j1), (i2, j2) in zip(pairs, pairs[1:]):
        if 1 < i2 - i1 == j2 - j1 <= 4:
            for t in range(1, i2 - i1):
                if a[i1 + t] != b[j1 + t]:
                    swaps[a[i1 + t], b[j1 + t]] += 1
    group: dict[int, int] = {}

    def find(x):
        while group.get(x, x) != x:
            x = group[x]
        return x

    for (u, v), c in swaps.most_common():
        if c < min_count:
            break
        if c >= min_share * min(ca[u], cb[v]) and c == max(n for (x, y), n in swaps.items() if x == u or y == v):
            group[find(u)] = find(v)
    return {x: find(x) for x in set(a) | set(b)}


def _stretches(low, extend) -> list[tuple[int, int]]:
    """Stretches where `low` holds, each widened while `extend` holds."""
    out, i, n = [], 0, len(low)
    while i < n:
        if not low[i]:
            i += 1
            continue
        j = i
        while j < n and low[j]:
            j += 1
        a, b = i, j
        while a > 0 and extend[a - 1]:
            a -= 1
        while b < n and extend[b]:
            b += 1
        out.append((a, b))
        i = max(j, b)
    return out


def _cheapest(size, weight, cost, lo: int, hi: int) -> tuple[int, int]:
    """The block in [lo, hi) whose weights add up to about `size` at the lowest cost per weight."""
    best = None
    cw = np.concatenate([[0.0], np.cumsum(weight[lo:hi])])
    cc = np.concatenate([[0.0], np.cumsum(cost[lo:hi])])
    for s in range(hi - lo):
        e = int(np.searchsorted(cw, cw[s] + size - 1e-9))
        if e > hi - lo:
            break
        e = max(e, s + 1)
        v = (cc[e] - cc[s]) / max(cw[e] - cw[s], 1e-9)
        if best is None or v < best[0]:
            best = (v, lo + s, lo + e)
    return best[1:] if best else (lo, hi)


class _Matches:
    """The sounds heard (a) matched to those of the text (b).

    pairs: (place in a, place in b) of each match, mi and mj the same as arrays. solid: which of them can be trusted.
    pace: heard sounds per written sound, where both sides have the same."""

    def __init__(self, a: list[int], b: list[int], table: np.ndarray | None):
        if table is not None:
            other = written_differently(a, b, table)
            b = [other.get(x, x) for x in b]
        self.text = b
        P = match(a, b)
        merged = same_sound(a, b, P)
        if any(k != v for k, v in merged.items()):
            a, b = [merged[x] for x in a], [merged[x] for x in b]
            P = match(a, b)
        self.a, self.b, self.pairs = a, b, P
        self.mi, self.mj = np.array([i for i, _ in P], int), np.array([j for _, j in P], int)
        # A match counts as solid when it sits in a run of three and most of what is around it, on
        # both sides, is matched too. Where one side has a long stretch the other lacks, the few
        # sounds of the short side always find partners somewhere in it, some of them in runs.
        have = set(P)
        in_run = [any((i + k, j + k) in have and (i + n, j + n) in have for k, n in ((-1, 1), (1, 2), (-1, -2))) for i, j in P]
        dense = [self._dense(len(side), at)[at] >= DENSE for side, at in ((a, self.mi), (b, self.mj))]
        self.solid = np.array(in_run, bool) & dense[0] & dense[1]
        self.pace = self._pace()

    def _pace(self) -> float:
        """Counted between solid matches close to each other. Over everything it would be wrong as soon as one side has a
        passage that the other lacks, which is what it is there to find."""
        at = np.flatnonzero(self.solid)
        i, j = np.diff(self.mi[at]), np.diff(self.mj[at])
        close = (i <= CLOSE) & (j <= CLOSE)
        return float((i[close].sum() + USUAL_PACE * CLOSE) / (j[close].sum() + CLOSE))

    @staticmethod
    def _dense(n: int, at: np.ndarray) -> np.ndarray:
        hit = np.zeros(n)
        hit[at] = 1
        return _around(hit, DENSE_SPAN) / DENSE_SPAN

    def around(self, lo: int, hi: int, key: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
        """The nearest solid matches on either side of [lo, hi), places in the side that `key` (mi or mj) is of."""
        left = int(np.searchsorted(key, lo)) - 1
        right = int(np.searchsorted(key, hi))
        while left >= 0 and not self.solid[left]:
            left -= 1
        while right < len(self.pairs) and not self.solid[right]:
            right += 1
        return self.pairs[left] if left >= 0 else (-1, -1), self.pairs[right] if right < len(self.pairs) else (len(self.a), len(self.b))


class Evidence:
    """What the rough line-up found.

    said: one bool per word. blocks: [(first word, end word)] of passages never said.
    extra: [(first, end)] in `heard` of speech the text does not cover.
    settled: blocks found while other speech was heard clearly in their place, and where that is in `heard`. The exact model only
    places their ends: it lays words over any speech, so it would keep them all.
    first, last: for each word, the first and last row matched to it (None when nothing solid matched).

    table: one row of features per unit (`sounds` has it); with it, symbols the text and the
    speech model write differently are brought together before matching.
    """

    def __init__(self, log_probs: np.ndarray, word_units: Sequence[Sequence[int]], table: np.ndarray | None = None):
        self.heard = heard(log_probs, FIRST_SOUND)
        self.rows = len(log_probs)
        self.log_probs = log_probs
        self._of_word = [i for i, w in enumerate(word_units) for _ in w]
        self.units = [u for w in word_units for u in w]
        self._begin = np.concatenate([[0], np.cumsum([len(w) for w in word_units])]).astype(int)
        m = _Matches([h[0] for h in self.heard], [u for w in word_units for u in w], table)
        self._units = m.b
        self.matched = len(m.pairs) / max(len(m.b), 1)
        self.said = np.ones(len(word_units), bool)
        self.settled: dict[tuple[int, int], tuple[int, int]] = {}
        self._instead: list[tuple[int, int]] = []  # what was heard in place of those
        self.blocks = self._never_said(m, log_probs)
        for i, j in self.blocks:
            self.said[i:j] = False
        self.extra = self._not_covered(m)

        in_extra = np.zeros(len(m.a), bool)
        for i, j in self.extra:
            in_extra[i:j] = True
        self.first: list[int | None] = [None] * len(word_units)
        self.last: list[int | None] = [None] * len(word_units)
        self.likely: dict[int, tuple[int, int]] = {}  # word -> its rows, by any match at all outside the passages above
        for (i, j), ok in zip(m.pairs, m.solid):
            w = self._of_word[j]
            if not in_extra[i] and self.said[w]:
                self.likely[w] = (self.likely.get(w, self.heard[i][1:])[0], self.heard[i][2])
            if ok and not in_extra[i] and self.said[w]:
                self.last[w] = self.heard[i][2]
                if self.first[w] is None:
                    self.first[w] = self.heard[i][1]

    def _never_said(self, m: _Matches, log_probs: np.ndarray) -> list[tuple[int, int]]:
        """Passages of the text, as (first word, end word), that nothing heard belongs to."""
        begin, of_word, nw, nb = self._begin, self._of_word, len(self.said), len(m.b)
        size = np.maximum(np.diff(begin), 1).astype(float)
        hit = np.bincount(np.asarray(of_word, int)[m.mj], minlength=nw).astype(float)
        blocks: list[tuple[int, int]] = []
        for i, j in _stretches(_around(hit, 5) / _around(size, 5) < UNMATCHED_WORDS, hit / size < UNMATCHED_WORD):
            (iL, jL), (iR, jR) = m.around(begin[i], begin[j], m.mj)
            surplus = (jR - jL - 1) - (iR - iL - 1) / m.pace
            if min(jR - jL, iR - iL) > MIN_SOUNDS and (not blocks or begin[blocks[-1][1]] <= jL + 1):
                other = self._something_else(m, log_probs, iL, jL, iR, jR)
                if other:
                    blocks += other
                    continue
            if surplus < MIN_SOUNDS:
                continue
            if (jR - jL) * (iR - iL) <= FULL_TABLE:
                g0, g1 = one_gap(m.a[iL + 1 : iR], m.b[jL + 1 : jR])
                inside = np.zeros(nb, bool)
                inside[jL + 1 + g0 : jL + 1 + g1] = True
                around = range(of_word[min(jL + 1, nb - 1)], of_word[max(jR - 1, 0)] + 1)
                ws = [w for w in around if begin[w + 1] > begin[w] and inside[begin[w] : begin[w + 1]].mean() >= 0.5]
                if len(ws) < 2:
                    continue
                s, e = ws[0], ws[-1] + 1
            else:
                wl = of_word[jL + 1] if jL + 1 < nb else nw - 1
                wr = of_word[jR - 1] + 1 if jR - 1 >= 0 else 0
                s, e = _cheapest(surplus, size, hit, max(min(wl, i), 0), min(max(wr, j), nw))
            if not blocks or s >= blocks[-1][1]:
                blocks.append((s, e))
        return blocks

    def _something_else(self, m: _Matches, log_probs: np.ndarray, iL: int, jL: int, iR: int, jR: int) -> list[tuple[int, int]]:
        """Words between two solid matches that were not said while something else was, as (first word, end word)."""
        r0, r1 = self.heard[iL][2] + 1 if iL >= 0 else 0, self.heard[iR][1] if iR < len(m.a) else self.rows
        words = np.flatnonzero((self._begin > jL) & (self._begin <= jR))
        if r1 <= r0 or not len(words) or (r1 - r0) * (jR - jL) > LARGEST:
            return []
        found, clear = [], log_probs[r0:r1].max(axis=1)
        for t0, t1, a, b in passed_over(log_probs[r0:r1], m.text[jL + 1 : jR], self._begin[words] - jL - 1):
            inside = [i for i in range(iL + 1, iR) if t0 <= self.heard[i][1] - r0 < t1]
            s, e = int(words[a]), int(words[b])
            if self._begin[e] - self._begin[s] < MIN_SOUNDS:
                continue
            if len(inside) < MIN_SOUNDS:  # hardly anything was heard there
                found.append((s, e))
                continue
            if clear[t0:t1].mean() < CLEARLY:
                continue
            found.append((s, e))
            self.settled[s, e] = (inside[0], inside[-1] + 1)
            if (self.heard[inside[-1]][2] - self.heard[inside[0]][1]) * FRAME >= MIN_EXTRA:
                self._instead.append((inside[0], inside[-1] + 1))
        return found

    def _not_covered(self, m: _Matches) -> list[tuple[int, int]]:
        """Stretches of what was heard, as (first, end), that the text does not have."""
        extra: list[tuple[int, int]] = []
        na, nb = len(m.a), sum(int(self._begin[w + 1] - self._begin[w]) for w in np.flatnonzero(self.said))
        if not na or len(m.pairs) < WEAK * nb:
            return self._instead
        hit = np.zeros(na)
        hit[m.mi] = 1
        stretches = _stretches(_around(hit, HEARD_SPAN) / HEARD_SPAN < UNMATCHED_HEARD, hit < 0.5)
        elsewhere = np.zeros(na, bool)  # more of the same: it tells nothing about the voice that reads the text
        for i, j in stretches:
            elsewhere[i:j] = j - i >= FOREIGN
        for i, j in stretches:
            (iL, jL), (iR, jR) = m.around(i, j, m.mi)
            surplus = (iR - iL - 1) - (jR - jL - 1) * m.pace
            if surplus < MIN_SOUNDS:
                continue
            if (jR - jL) * (iR - iL) <= FULL_TABLE:
                g0, g1 = one_gap(m.b[jL + 1 : jR], m.a[iL + 1 : iR], iL < 0, iR == na)
                s, e = iL + 1 + g0, iL + 1 + g1
            else:
                s, e = _cheapest(surplus, np.ones(na), hit, iL + 1, iR)
            if e - s < MIN_SOUNDS:
                continue
            # What is matched outside the two anchors says how well this voice is recognized at
            # all. Inside them the count is no guide: a short text spreads over a long stretch.
            around = np.r_[max(0, iL - BESIDE) : iL + 1, iR : min(iR + BESIDE, na)]
            beside = hit[around[~elsewhere[around]]]
            nearby = beside.mean() if len(beside) else 1.0
            seconds = (self.heard[e - 1][2] - self.heard[s][1]) * FRAME
            # a poorly recognized voice leaves short unmatched stretches of its own
            if nearby < NEARBY or seconds < (MIN_EXTRA if nearby >= WEAK else LONG_EXTRA):
                continue
            if not extra or s >= extra[-1][1]:
                extra.append((s, e))
        return sorted(self._instead + [x for x in extra if all(x[1] <= i or x[0] >= j for i, j in self._instead)])

    def cut_row(self, w: int) -> int | None:
        """A row between word w - 1 and word w, or None when the matches do not give one."""
        if w <= 0:
            return 0
        if w >= len(self.said):
            return self.rows
        a, b = self.last[w - 1], self.first[w]
        if a is None or b is None or b <= a or not (self.said[w - 1] and self.said[w]):
            return None
        return _between(a, b, self.rows)

    def uncovered(self) -> list[tuple[float, float]]:
        """(start, end) in seconds of the speech the text does not cover."""
        H = self.heard
        return [(FRAME * H[a][1] + FIRST_FRAME, FRAME * H[b - 1][2] + FIRST_FRAME) for a, b in self.extra]


Score = Callable[..., "float | None"]


def _read_as(log_probs: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """How well each row of `orders` (units) fits the quick read of a stretch, with anything before and after it."""
    e = log_probs - log_probs.max(axis=1, keepdims=True)
    N, K = len(orders), 2 * orders.shape[1] + 1
    symbols = np.zeros((N, K), int)  # a pause, a sound, a pause, ... as in `passed_over`
    symbols[:, 1::2] = orders
    leap = np.full((N, K), -1e9)
    leap[:, 3::2][orders[:, 1:] != orders[:, :-1]] = 0.0
    x = np.full((N, K + 2), -1e9)  # two places in front that are never reached
    x[:, 2] = 0.0
    for row in e:
        y = np.maximum(np.maximum(x[:, 2:], x[:, 1:-1]), x[:, :-2] + leap)
        y[:, 1:-1] += row[symbols[:, 1:-1]]
        x[:, 2:] = y
    return x[:, -2:].max(axis=1)


def _own_order(ev: Evidence, word_sounds: Sequence[Sequence[str]], score: Score, f0: int, f1: int, s: int, e: int) -> float | None:
    """How much better words s to e fit somewhere in these rows than the same sounds in other orders; None when they do not fit in.

    The model lays any words over any speech, so how well they fit says little by itself. Words that were not said fit about as
    well as their own sounds in another order. Words that were said fit much better, also where the voice is hard to make out.
    The networks and the quick read are asked apart: where one of them takes the wrong side, the other seldom does."""
    words = word_sounds[s:e]
    sounds, ends = [x for w in words for x in w], np.cumsum([0] + [len(w) for w in words])
    own = score(f0, f1, [list(w) for w in words], over=[(f0, f1)])
    if own is None:
        return None
    rng, others = np.random.default_rng(0), []
    for _ in range(SHUFFLES):
        mixed = [sounds[k] for k in rng.permutation(len(sounds))]
        others.append(score(f0, f1, [mixed[x:y] for x, y in zip(ends, ends[1:])], over=[(f0, f1)]))
    others = [x for x in others if x is not None]
    if not others:
        return None
    units = np.asarray(ev.units[ev._begin[s] : ev._begin[e]], int)
    read = _read_as(ev.log_probs[f0:f1], np.stack([units] + [rng.permutation(units) for _ in range(MORE)])) if len(units) else np.zeros(2)
    return own - sum(others) / len(others) + max(float(read[0] - read[1:].mean()), 0.0)


def _ends_of(ev: Evidence, word_sounds: Sequence[Sequence[str]], score: Score, s: int, e: int, before: int, after: int, context: int) -> tuple[int, int]:
    """Where a passage ends on either side that was not said while something else was: the words at its ends are tried one by one."""
    i, j = ev.settled[s, e]
    r0, r1 = ev.heard[i][1], ev.heard[j - 1][2] + 1
    sounds = lambda a, b: sum(map(len, word_sounds[a:b]))
    lo, hi = max(s - context, before), min(e + context, after)
    while lo > before and ev.cut_row(lo) is None:
        lo -= 1
    while hi < after and ev.cut_row(hi) is None:
        hi += 1

    def best(places: Iterable[int], f0: int, f1: int, over: tuple[int, int], words: Callable[[int], tuple[int, int]], now: int) -> int:
        if f1 - f0 > MAX_ROWS or f1 <= f0:
            return now
        fit = {x: score(f0, f1, word_sounds[slice(*words(x))], [over]) for x in places if sounds(*words(x))}
        if fit.get(now) is None:
            return now
        line = EDGE_WORTH * max(fit[now] / sounds(*words(now)), 0.0)
        return max((x for x in fit if fit[x] is not None), key=lambda x: fit[x] - line * sounds(*words(x)))

    def alone(places: Iterable[int], f0: int, f1: int, words: Callable[[int], tuple[int, int]], now: int) -> int:
        """The same where the passage reaches the end of the text, and no words beside it tell what a sound of this voice is worth."""
        if f1 - f0 > MAX_ROWS or f1 <= f0:
            return now
        better = {x: _own_order(ev, word_sounds, score, f0, f1, *words(x)) for x in places if sounds(*words(x))}
        gain = {x: v - OWN_ORDER * sounds(*words(x)) - AT_LEAST for x, v in better.items() if v is not None}
        return max((x for x in gain if gain[x] > 0), key=lambda x: gain[x], default=now)

    f0, f1 = ev.cut_row(lo), ev.cut_row(hi)
    if s == 0:
        s = alone(range(1, min(FIRST_WORDS, e - 1) + 1), 0, min(r0 + EDGE_ROWS, r1), lambda x: (0, x), s)
    elif lo < s and f0 is not None:
        end = min(r0 + EDGE_ROWS, r1)
        s = best(range(max(s - EDGE_WORDS, lo + 1), min(s + EDGE_WORDS, e - 1) + 1), f0, end, (max(r0 - EDGE_ROWS, f0), end), lambda x: (lo, x), s)
    if e == len(word_sounds):
        e = alone(range(max(e - FIRST_WORDS, s + 1), e), max(r1 - EDGE_ROWS, r0), ev.rows, lambda x: (x, len(word_sounds)), e)
    elif hi > e and f1 is not None:
        start = max(r1 - EDGE_ROWS, r0)
        e = best(range(max(e - EDGE_WORDS, s + 1), min(e + EDGE_WORDS, hi - 1) + 1), start, f1, (start, min(r1 + EDGE_ROWS, f1)), lambda x: (x, hi), e)
    return s, e


def _said_after_all(ev: Evidence, word_sounds: Sequence[Sequence[str]], score: Score, s: int, e: int) -> bool:
    """Whether a passage was said although something else seemed to be heard in its place."""
    i, j = ev.settled[s, e]
    a, b = ev.cut_row(s), ev.cut_row(e)
    f0, f1 = ev.heard[i][1], ev.heard[j - 1][2] + 1
    f0, f1 = f0 if a is None else min(a, f0), f1 if b is None else max(b, f1)
    better = _own_order(ev, word_sounds, score, f0, f1, s, e) if 0 < f1 - f0 <= MAX_ROWS else None
    return better is not None and better >= OWN_ORDER * sum(map(len, word_sounds[s:e])) + AT_LEAST


def _placed(ev: Evidence, word_sounds: Sequence[Sequence[str]], score: Score, extra: tuple[int, int], context: int, first: int, end: int) -> tuple[int, int] | None:
    """Where in `heard`, from first to end, speech that the text does not have really is, or None when the words of the text were
    said there: loud noise makes up sounds. The quick read finds how much of it there is, but may place it a second or two off."""
    a, b = ev.heard[extra[0]][1], ev.heard[extra[1] - 1][2] + 1
    known = [w for w in range(len(ev.said)) if ev.said[w] and ev.first[w] is not None]
    lo = max((w for w in known if ev.last[w] <= a), default=0)
    hi = min((w + 1 for w in known if ev.first[w] >= b), default=len(ev.said))
    lo, hi = max(lo - context // 2, 0), min(hi + context // 2, len(ev.said))
    while lo > 0 and ev.cut_row(lo) is None:
        lo -= 1
    while hi < len(ev.said) and ev.cut_row(hi) is None:
        hi += 1
    f0, f1 = ev.cut_row(lo), ev.cut_row(hi)
    words = [word_sounds[w] for w in range(lo, hi) if ev.said[w]]
    if f1 - f0 > MAX_ROWS or not any(words):
        return extra
    there = score(f0, f1, words, over=[(max(a, f0), min(b, f1))])
    if there is None:
        return extra

    @functools.lru_cache(maxsize=None)
    def cost(d: int, inside: int = INSIDE) -> float:
        """What it costs to keep the words out of it, all but so many rows at its ends, when it lies d sounds further on."""
        i, j = extra[0] + d, extra[1] + d
        if i < first or j > end:
            return np.inf
        shut = max(ev.heard[i][1] + inside, f0), min(ev.heard[j - 1][2] + 1 - inside, f1)
        if shut[0] >= shut[1]:
            return 0.0 if d == 0 else np.inf
        elsewhere = score(f0, f1, words, shut=[shut])
        return np.inf if elsewhere is None else there - elsewhere

    close = functools.partial(cost, inside=CLOSELY)  # to its very ends, or the words could lie half a second inside it
    at = 0
    if close(0) > IN_PLACE:
        at = min(sorted(range(-MOVED, MOVED + 1, MOVED_BY), key=abs), key=close)
        at = min(sorted(range(at - MOVED_BY + 1, at + MOVED_BY), key=lambda d: abs(d - at)), key=close)
    if min(cost(at), close(at)) >= max(MISSED * (b - a) * FRAME, MISSED_AT_ONCE):
        return None
    return extra[0] + at, extra[1] + at


def refine(ev: Evidence, word_sounds: Sequence[Sequence[str]], score: Score, reach: int = 10, context: int = 12, keep_line: float = KEEP_LINE, at_once: int = 1) -> None:
    """Let the exact model place each never-said passage, or overrule it.

    score(first row, end row, sounds per word, over=[(first row, end row)], shut=[...]): how well those words fit that stretch of
    audio, None when they do not fit in. `over`: rows where silence costs nothing. `shut`: the same, and no word begins or ends there.
    The passage is slid up to `reach` words either way, left where the rest fits best for the sounds taken out, and then
    each end may still move, a word at a time. If taking it out costs more than `keep_line` per sound even there, it was
    said after all.
    at_once: positions tried at the same time.
    """
    said, nw = ev.said, len(ev.said)
    sounds = lambda a, b: sum(map(len, word_sounds[a:b]))
    for n, (s, e) in enumerate(ev.blocks):
        before = ev.blocks[n - 1][1] if n else 0
        after = ev.blocks[n + 1][0] if n + 1 < len(ev.blocks) else nw
        if (s, e) in ev.settled and _said_after_all(ev, word_sounds, score, s, e):
            place = ev.settled.pop((s, e))
            ev.extra = [x for x in ev.extra if x != place]
            said[s:e] = True
            continue
        if (s, e) in ev.settled:
            ev.blocks[n] = at = _ends_of(ev, word_sounds, score, s, e, before, after, context)
            said[s:e], said[at[0] : at[1]] = True, False
            i, j = ev.settled[s, e]
            if (i, j) in ev.extra:  # it does not reach over words given back at the ends: about as many sounds are heard as written
                i1, j1 = i + int(ev._begin[max(at[0], s)] - ev._begin[s]), j - int(ev._begin[e] - ev._begin[min(at[1], e)])
                if i1 < j1:
                    ev.extra[ev.extra.index((i, j))] = i1, j1
                    ev.settled[at] = i1, j1
            continue
        lo, hi = max(0, s - context, before), min(nw, e + context, after)
        while lo > 0 and ev.cut_row(lo) is None:
            lo -= 1
        while hi < nw and ev.cut_row(hi) is None:
            hi += 1
        if lo < before or hi > after:
            continue
        f0, f1 = ev.cut_row(lo), ev.cut_row(hi)
        if f1 - f0 > MAX_ROWS:  # too little matched around it to give the model a bounded stretch
            continue

        others = [(max(ev.heard[i][1] + INSIDE, f0), min(ev.heard[j - 1][2] + 1 - INSIDE, f1)) for i, j in ev.extra]
        others = [(a, b) for a, b in others if a < b]
        tried = functools.partial(score, f0, f1, shut=others) if others else functools.partial(score, f0, f1)
        everything = tried(word_sounds[lo:hi])  # first and alone, so that the audio is listened to once
        lowest, highest = 0 if lo == 0 else lo + 1, nw if hi == nw else hi - 1  # a word is left beside it, except at the ends of the text
        shifts = range(-min(reach, max(s - lowest, 0)), min(reach, max(highest - e, 0)) + 1)
        with ThreadPoolExecutor(at_once) as pool:
            fit: dict[tuple[int, int], float | None] = {}

            def fits(places: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
                new = [x for x in places if x not in fit]
                fit.update(zip(new, pool.map(tried, [list(word_sounds[lo:a]) + list(word_sounds[b:hi]) for a, b in new])))
                return [x for x in places if fit[x] is not None]

            slid = fits([(s + d, e + d) for d in shifts])
            if not slid:
                continue
            worth = max(fit[x] / max(sounds(lo, x[0]) + sounds(x[1], hi), 1) for x in slid)
            price = min(PER_SOUND, OF_WORTH * max(worth, 0.0))
            gain = lambda x: fit[x] + price * sounds(*x)
            at = max(slid, key=gain)
            for _ in range(reach):
                a, b = at
                near = [(a, b), (a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)]
                at = max(fits([(x, y) for x, y in near if min(lowest, a) <= x < y <= max(highest, b)]), key=gain)
                if at == (a, b):
                    break
        cost = None if everything is None else (fit[at] - everything) / max(sounds(*at), 1)
        said[s:e] = True
        if cost is None or cost >= keep_line:
            said[at[0] : at[1]] = False
            ev.blocks[n] = at
    for w in range(nw):
        if not said[w]:
            ev.first[w] = ev.last[w] = None
    ev.blocks = [x for x in ev.blocks if not said[slice(*x)].all()]
    kept: list[tuple[int, int]] = []
    for n, x in enumerate(ev.extra):
        first, end = kept[-1][1] if kept else 0, ev.extra[n + 1][0] if n + 1 < len(ev.extra) else len(ev.heard)
        place = x if x in ev.settled.values() else _placed(ev, word_sounds, score, x, context, first, end)
        if place is not None:
            kept.append(place)
    ev.extra = kept


def widest(ev: Evidence, rooms: Sequence[tuple[float, float]]) -> list[tuple[float, float, list[int]] | None]:
    """The passages of `ev.extra` once the words are placed: all that was heard from the end of the word before to the start of the
    word after, which are the `rooms`, but not across a long pause. -> (start, end, units heard), or None where the words left nothing."""
    begins, ends = (np.array([h[c] for h in ev.heard]) * FRAME + FIRST_FRAME for c in (1, 2))
    out: list[tuple[float, float, list[int]] | None] = []
    for n, ((i, j), (left, right)) in enumerate(zip(ev.extra, rooms)):
        lowest = ev.extra[n - 1][1] if n else 0
        highest = ev.extra[n + 1][0] if n + 1 < len(ev.extra) else len(ev.heard)
        while i < j and (begins[i] + ends[i]) / 2 < left:
            i += 1
        while i < j and (begins[j - 1] + ends[j - 1]) / 2 > right:
            j -= 1
        if i == j:
            out.append(None)
            continue
        while i > lowest and begins[i - 1] >= left and begins[i] - ends[i - 1] <= SAME_TALK:
            i -= 1
        while j < highest and ends[j] <= right and begins[j] - ends[j - 1] <= SAME_TALK:
            j += 1
        out.append((float(max(begins[i], left)), float(min(ends[j - 1], right)), [h[0] for h in ev.heard[i:j]]))
    return out


def pieces(ev: Evidence, aim: float = 15.0, shortest: float = 8.0, longest: float = 24.0) -> list[tuple[int, int, list[int]]]:
    """[(first row, end row, words)]: the words that were said, cut where the matches show a pause."""
    words = [w for w in range(len(ev.said)) if ev.said[w]]
    out, start, cur = [], 0, []
    for x, w in enumerate(words):
        cur.append(w)
        if x + 1 == len(words):
            break
        nxt = words[x + 1]
        if ev.last[w] is None or ev.first[nxt] is None or ev.first[nxt] <= ev.last[w]:
            continue
        cut = _between(ev.last[w], ev.first[nxt], ev.rows)
        seconds, gap = (cut - start) * FRAME, ev.first[nxt] - ev.last[w]
        if seconds >= longest or (seconds >= aim and gap >= 4) or (seconds >= shortest and gap >= 10):
            out.append((start, cut, cur))
            start, cur = cut, []
    if cur:
        out.append((start, max(ev.rows, start + 1), cur))
    return [q for p in out for q in _halve(ev, *p)]


def widened(ev: Evidence, f0: int, f1: int, words: Sequence[int]) -> tuple[int, int, bool, bool]:
    """A piece with the word before it and the word after it, so that the edges next to a cut are heard from both sides.

    -> (first row, end row, whether a word was added in front, and behind)."""
    a, b = words[0], words[-1]
    r0 = ev.cut_row(a - 1) if a > 0 and f0 > 0 and ev.cut_row(a) is not None else None
    r1 = ev.cut_row(b + 2) if b + 1 < len(ev.said) and f1 < ev.rows and ev.cut_row(b + 1) is not None else None
    front, behind = r0 is not None and f0 - WIDEN <= r0 < f0, r1 is not None and f1 < r1 <= f1 + WIDEN
    return (r0 if front else f0), (r1 if behind else f1), front, behind


def _halve(ev: Evidence, f0: int, f1: int, words: list[int]) -> list[tuple[int, int, list[int]]]:
    """A piece too long for one search, made shorter: a long pause or a minute of other speech is in it.

    The ends that hold none of its words go first. If that is not enough, few words are searched
    for in all of it, and many are cut in two at the longest gap the quick read shows, or near the
    middle where there is none.
    """
    if f1 - f0 <= MAX_ROWS:
        return [(f0, f1, words)]
    sounds = np.cumsum([0] + [int(ev._begin[w + 1] - ev._begin[w]) for w in words])
    skip = {i for a, b in ev.extra for i in range(a, b)}
    heard = [h for i, h in enumerate(ev.heard) if i not in skip and f0 <= h[1] and h[2] < f1]
    likely = [k for k, w in enumerate(words) if w in ev.likely]
    if likely and heard:
        a, b = likely[0], likely[-1]
        f0 = max(f0, min(ev.likely[words[a]][0] - ROOM - SLOWLY * int(sounds[a]), heard[0][1] - ROOM))
        f1 = min(f1, max(ev.likely[words[b]][1] + ROOM + SLOWLY * int(sounds[-1] - sounds[b + 1]), heard[-1][2] + ROOM))
    if f1 - f0 <= MAX_ROWS or len(words) < 2 or f1 - f0 <= FEW_WORDS * MAX_ROWS and (f1 - f0) * sounds[-1] <= MAX_ROWS * MOST_AT_ONCE:
        return [(f0, f1, words)]
    found = [k for k, w in enumerate(words) if ev.first[w] is not None]
    H = [(0, f0, f0), *heard, (0, f1, f1)]
    k = max(range(len(H) - 1), key=lambda k: H[k + 1][1] - H[k][2])
    last, first = H[k][2], H[k + 1][1]
    if first - last < GAP:  # it was spoken all through and nothing matched: share the time out by the number of words
        half = len(words) // 2
        aim = f0 + (f1 - f0) * half // len(words)
        near = [(b[1] - a[2], (a[2] + b[1] + 1) // 2) for a, b in zip(H, H[1:]) if abs((a[2] + b[1]) // 2 - aim) <= GAP]
        cut = min(max(max(near, key=lambda x: x[0])[1] if near else aim, f0 + 1), f1 - 1)
        return _halve(ev, f0, cut, words[:half]) + _halve(ev, cut, f1, words[half:])
    cut = min(max(_between(last, first, ev.rows), f0 + 1), f1 - 1)
    # words that matched stay on their side of the gap; the ones between go where they fit what was heard best
    lo = max((n + 1 for n in found if ev.last[words[n]] <= last), default=0)
    hi = min((n for n in found if n >= lo and ev.first[words[n]] >= first), default=len(words))
    if lo < hi:
        since = ev.last[words[lo - 1]] if lo else -1
        until = ev.first[words[hi]] if hi < len(words) else ev.rows
        before, behind = [h[0] for h in heard if since < h[1] and h[2] <= last], [h[0] for h in heard if first <= h[1] and h[2] < until]
        text = [u for w in words[lo:hi] for u in ev._units[ev._begin[w] : ev._begin[w + 1]]]
        if len(text) * (len(before) + len(behind)) <= FULL_TABLE:
            # sounds next to the gap may belong to it, so leaving them out costs less than a wrong one
            fits = lambda a, b: (_table(a, b) + 0.3 * np.arange(len(b), -1, -1)).min(axis=1)
            front, back = fits(text, before), fits(text[::-1], behind[::-1])[::-1]
            ends = sounds[lo : hi + 1] - sounds[lo]
            lo += int((front + back)[ends].argmin())
    parts = [(f0, cut, words[:lo]), (cut, f1, words[lo:])]
    return [q for p in parts if p[2] for q in _halve(ev, *p)]
