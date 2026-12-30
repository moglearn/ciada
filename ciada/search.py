"""From scores to times.

An alignment is the list of moments at which one sound changes into the next, with an optional
pause between words. Every such list gets a score (the sum of the scores of its changes), and
instead of taking the single best list the search weighs all of them: for each edge it finds
the time that keeps most of the weight within 40 ms. The same pass tells how spread out the
weight of an edge is, which is what the give-or-take ranges are read from.

Memory grows with (5 ms steps) x (sounds + words); `align` cuts long recordings into pieces
before they get here.
"""

from __future__ import annotations

import functools
import json
import math
import sys
import unicodedata
from importlib import resources
from typing import Callable, NamedTuple, Sequence

import numpy as np

from .network import Scores
from .speech import STEP, side_by_side

NEG = -1e9
RANGE = 400.0  # how far apart (as logarithms) the plain numbers of one stretch may lie
REACH = 8  # an edge goes where most of its weight lies within +- 8 steps (40 ms); `_place` needs a power of two
NEAR = 4  # steps (20 ms): weight this close to the chosen time is what `sure` counts
CUT = 1e-24  # a share of the whole weight that is too small to change any number that comes out
UNSURE = 0.85  # below this mean sureness, sound lengths help place the edges
HOLD = 0.8  # seconds: a sound that lasts longer has probably swallowed something
SHUT = -60.0  # what an edge scores where no word may have one
FREE = 0.01  # what a step in a pause scores at least in the second search
MOVED = 0.1  # seconds a word must give up at one end before it takes its times from the second search
LONGEST = 300  # steps (1.5 s) a sound may last when its length counts
OPEN_PENALTY = 5.0  # what entering a sound costs when the audio may stop before the text does


class Path(NamedTuple):
    start: np.ndarray  # [K] seconds
    end: np.ndarray  # [K]
    sure: np.ndarray  # [K] share of the weight of a sound's start that lies within 20 ms of it
    start_spread: np.ndarray  # [K] mean distance (seconds) of that weight from the chosen time
    end_spread: np.ndarray  # [K]
    total: float  # log of the summed weight of all alignments


def flat(word_sounds: Sequence[Sequence[str]]) -> tuple[list[str], list[int]]:
    """The sounds of all words in a row, and which word each belongs to."""
    return [s for w in word_sounds for s in w], [i for i, w in enumerate(word_sounds) for _ in w]


class Weighed(Scores):
    """Scores with the changes as plain numbers as well, for a text that is searched more than once with other pauses."""

    ways: dict[str, dict[int, np.ndarray]]  # by the kind of change and its row

    def _replace(self, **new) -> Weighed:
        assert set(new) <= {"pause"}
        s = super()._replace(**new)
        s.ways = self.ways
        return s


def weighed(s: Scores, word: Sequence[int]) -> Weighed:
    K = len(word)
    begins = [k for k in range(K) if k == 0 or word[k] != word[k - 1]]  # pauses are only possible here and after the last sound
    rows = [("change", k) for k in range(1, K)] + [("from_pause", k) for k in begins] + [("to_pause", k) for k in begins + [K]]
    out = np.empty((len(rows), s.change.shape[1]))

    def some(i: int) -> None:
        for (kind, k), x in zip(rows[i : i + 16], out[i : i + 16]):
            np.exp(getattr(s, kind)[k], x, dtype=float)

    side_by_side(some, range(0, len(rows), 16))
    s = Weighed(*s)
    s.ways = {"change": {}, "from_pause": {}, "to_pause": {}}
    for (kind, k), x in zip(rows, out):
        s.ways[kind][k] = x
    return s


class _Row(NamedTuple):
    """One state's weights at every step, as plain numbers: the true weight is x * exp(log)."""

    x: np.ndarray
    log: float


class _Stay:
    """What staying in a state adds up to, step by step.

    Weights are kept without it, so that holding a state is a plain running sum. What is left out goes into the ways in
    and out of the state: `enter` and `leave` hold what a way at each step is multiplied by, and `up` what makes a kept
    weight the true one. The sum starts anew at `cuts`, where plain numbers would not hold its range."""

    def __init__(self, score: np.ndarray):
        q, steps = np.cumsum(score, dtype=float), len(score)
        cuts = [0]
        while cuts[-1] < steps:
            r = q[cuts[-1] :]
            wide = np.maximum.accumulate(r) - np.minimum.accumulate(r) > RANGE
            cuts.append(cuts[-1] + (max(int(wide.argmax()), 1) if wide[-1] else len(r)))
        before = [q[a - 1] for a in cuts[1:-1]]
        for a, b, x in zip(cuts[1:], cuts[2:], before):
            q[a:b] -= x
        self.cuts, self.up = cuts, np.exp(q)
        self.leave = np.append(1.0, self.up[:-1])
        self.enter = 1.0 / self.leave
        self.enter[cuts[:-1]] = 1.0


def _sums(x: np.ndarray, out: np.ndarray) -> None:
    """out = the running sums of x. Both have a whole number of blocks.

    One addition has to wait for the one before it, so a plain running sum is slow. Within blocks the sums are a product
    with a triangle of ones, which the processor does many at a time."""
    if len(x) < 1000 or not _FAST_PRODUCT:
        np.add.accumulate(x, 0, None, out)
        return
    y = out.reshape(-1, _BLOCK)
    np.dot(x.reshape(-1, _BLOCK), _ONES, y)
    y[1:] += np.add.accumulate(y[:-1, -1])[:, None]


_BLOCK = 32
_ONES = np.triu(np.ones((_BLOCK, _BLOCK)))
_FAST_PRODUCT = sys.platform != "emscripten"  # numpy in the browser has no fast matrix product


def _silence(pause: np.ndarray, block: int = 10, change: float = 10.0) -> np.ndarray:
    """[steps] whether the best way through these scores is in a pause there, when each change of mind costs `change`."""
    quiet, loud = 0.0, 0.0
    came: list[tuple[bool, bool]] = []  # for every block, whether the best way to be quiet, and to be loud, was quiet before it
    for x in np.add.reduceat(pause, np.arange(0, len(pause), block)).tolist():
        a, b = quiet >= loud - change, quiet - change > loud
        came.append((a, b))
        quiet, loud = (quiet if a else loud - change) + x, (quiet - change if b else loud)
    on, out = quiet > loud, []
    for a, b in reversed(came):
        out.append(on)
        on = a if on else b
    return np.repeat(np.array(out[::-1]), block)[: len(pause)]


class _Lattice:
    """The states in order, a pause (-1) before every word and after the last, and the sounds between them.

    A state's weights at all steps are worked out at once: once entered, a sound is held at no cost
    and a pause at the summed score of staying in it, so holding is a running sum. Everything is in
    plain numbers with one scale per state, which costs a fraction of adding up logarithms.

    Over long silences the weights grow beyond what plain numbers hold. Then every step's weights,
    in all states alike, are divided by what the silence is worth there (`level`), which changes no
    alignment's share of the whole."""

    def __init__(self, s: Scores, word: Sequence[int], penalty: float = 0.0):
        K, self.T = s.change.shape
        self.s = s
        self.first = math.exp(-penalty)  # weight of the first sound being there from the first step
        pause = np.array(np.broadcast_to(s.pause, self.T), float)
        self.level = 0.0
        self.in_pause, self.in_sound = _Stay(pause), None  # None: at no cost
        worth = np.where(_silence(pause), pause, 0.0)
        if worth.sum() > RANGE / 2:
            self.level = float(worth.sum())
            self.in_pause, self.in_sound = _Stay(pause - worth), _Stay(-worth)
        # what the ways into a state are multiplied by, by the kind of change
        to_pause, from_pause, change = self.in_pause.enter, self.in_pause.leave, None
        if self.in_sound:
            to_pause, from_pause = to_pause * self.in_sound.leave, from_pause * self.in_sound.enter
            change = self.in_sound.leave * self.in_sound.enter if len(self.in_sound.cuts) > 2 else None  # else it is 1 everywhere
        if penalty:
            from_pause, change = from_pause * self.first, np.full(self.T, self.first) if change is None else change * self.first
        self.by = {"to_pause": to_pause, "from_pause": from_pause, "change": change}
        self.states: list[int] = []
        self.ways: list[tuple[str, int]] = []  # how each state is entered from the one before it: the kind of change and its row in the scores
        for k in range(K):
            if k == 0 or word[k] != word[k - 1]:  # pauses are only possible here and after the last sound
                self.states += [-1, k]
                self.ways += [("to_pause", k), ("from_pause", k)]
            else:
                self.states.append(k)
                self.ways.append(("change", k))
        self.states.append(-1)
        self.ways.append(("to_pause", K))
        self.room = -(-self.T // _BLOCK) * _BLOCK
        self.entered, self.spare = np.zeros((2, self.room))  # work space; nothing is ever written behind step T

    def __len__(self) -> int:
        return len(self.states)

    def stay(self, j: int) -> _Stay | None:
        return self.in_pause if self.states[j] < 0 else self.in_sound

    def skips(self, j: int) -> bool:
        """Can state j also be entered from the one before the last, over a pause that is not there?"""
        return j > 1 and self.ways[j][0] == "from_pause"

    def way(self, s: Scores, kind: str, k: int, a: int, b: int, out: np.ndarray | None = None) -> np.ndarray:
        """[b - a] weight of a change at the steps from a to b, to read only."""
        by = self.by[kind]
        if isinstance(s, Weighed):
            x = s.ways[kind][k][a:b]
            return x if by is None else np.multiply(x, by[a:b], out)
        x = np.exp(getattr(s, kind)[k][a:b], out, dtype=float)
        if by is not None:
            x *= by[a:b]
        return x

    def enter(self, kind: str, before: _Row, s: Scores, k: int, over: _Row | None = None, first: float = 0.0, out: np.ndarray | None = None) -> _Row:
        """Being in a state, entered by row k of these scores from the state before it, or from the one before that (`over`);
        `first`: weight at the first step."""
        T, x, y = self.T, self.entered, self.spare[1 : self.T]
        out = np.empty(self.room) if out is None else out
        x[0] = first
        np.multiply(self.way(s, kind, k, 1, T, y), before.x[: T - 1], x[1:T])
        if over is not None:  # a pause has the scale of the sound before it
            x[1:T] += np.multiply(self.way(s, "change", k, 1, T, y), over.x[: T - 1], y)
        stay = self.in_pause if kind == "to_pause" else self.in_sound
        if stay is None or len(stay.cuts) == 2:
            _sums(x, out)
        else:
            carry = 0.0
            for a, b in zip(stay.cuts, stay.cuts[1:]):
                x[a] += carry
                np.add.accumulate(x[a:b], 0, None, out[a:b])
                carry = out[b - 1] * stay.up[b - 1]
        if kind == "to_pause":
            return _Row(out[:T], before.log)
        return _scaled(out[:T], before.log, float(out[T - 1]) if stay is None else float((out[:T] * stay.up).max()))

    def forward(self, keep: bool = True) -> list[_Row]:
        """Weight of every way to be in a state at a step (the last two states only, unless `keep`)."""
        A = np.empty((len(self) if keep else 3, self.room))
        x = A[0]
        if len(self.in_pause.cuts) == 2:
            x[:] = 1.0
        else:
            carry = 1.0
            for a, b in zip(self.in_pause.cuts, self.in_pause.cuts[1:]):
                x[a:b] = carry
                carry *= self.in_pause.up[b - 1]
        rows = [_Row(x[: self.T], 0.0)]  # the pause before the first word, held from the first step
        for j in range(1, len(self)):
            kind, k = self.ways[j]
            first = self.first if j == 1 else 0.0  # the first sound may be there from the first step
            rows.append(self.enter(kind, rows[-1], self.s, k, rows[-2] if self.skips(j) else None, first, A[j % len(A)]))
            if not keep:
                rows = rows[-2:]
        return rows

    def at_end(self, row: _Row, stay: _Stay | None) -> float:
        """The true weight of a row at the last step, but for its scale."""
        return float(row.x[-1]) * (float(stay.up[-1]) if stay else 1.0)

    def end(self, rows: list[_Row]) -> float:
        """Log of the weight of all alignments that reach the last sound or the pause after it."""
        a, b = rows[-2], rows[-1]
        return self.level + b.log + _log(self.at_end(b, self.in_pause) + self.at_end(a, self.in_sound) * _exp(a.log - b.log))


def _log(x: float) -> float:
    return math.log(x) if x > 0 else -math.inf


def _exp(x: float) -> float:
    return math.exp(min(x, 700.0))  # beyond 709 there is no plain number for it


def _scaled(x: np.ndarray, log: float, top: float) -> _Row:
    if 1e-30 < top < 1e30 or not 0 < top < math.inf:
        return _Row(x, log)
    x *= 1.0 / top
    return _Row(x, log + math.log(top))


def total(s: Scores, word: Sequence[int]) -> float:
    """Log of the summed weight of every alignment of these sounds to this audio: how well the text fits."""
    g = _Lattice(s, word)
    return max(g.end(g.forward(keep=False)), NEG)


def _place(pieces: list[list[tuple[int, np.ndarray]]], default: np.ndarray, least: float = 0.01):
    """The weight of every edge, as pieces (first step, weights) that add up -> its time in steps, the share of the weight
    within NEAR of it, the mean distance of the weight from it, and the whole weight. An edge with no more weight than `least` gets its default."""
    n, R = len(pieces), REACH
    x, sure, spread, whole = default.astype(float), np.ones(n), np.zeros(n), np.zeros(n)
    first = np.array([min((a for a, _ in p), default=0) for p in pieces])
    width = np.array([max((a + len(q) for a, q in p), default=0) for p in pieces]) - first
    order = np.argsort(width)
    for i in range(0, n, 32):  # edges of about the same width side by side
        rows = order[i : i + 32]
        start = first[rows] - 2 * R
        pad = np.zeros((len(rows), width[rows[-1]] + 4 * R))
        for y, k, s in zip(pad, rows.tolist(), start.tolist()):
            for a, q in pieces[k]:
                y[a - s : a - s + len(q)] += q
        near, size = pad, 1
        while 2 * size <= 2 * R + 1:  # sums over 2, 4, 8, 16 steps, then over all 2 REACH + 1
            near = near[:, :-size] + near[:, size:]
            size *= 2
        near = near[:, :-1] + pad[:, 2 * R :]
        g = near.argmax(axis=1)[:, None]
        at = g + np.arange(2 * R + 1)
        inside = np.take_along_axis(pad, at, 1)
        mean = (inside * (at + start[:, None])).sum(axis=1) / np.maximum(inside.sum(axis=1), 1e-300)  # `least` may be tiny too
        w = pad.sum(axis=1)
        away = np.abs(np.arange(pad.shape[1]) - (mean - start)[:, None])
        away *= pad
        whole[rows] = w
        some = w > least
        rows = rows[some]
        beside = np.rint((mean - start)[some]).astype(int)[:, None] + np.arange(-NEAR, NEAR + 1)  # an edge without weight has no mean
        x[rows], sure[rows] = mean[some], np.take_along_axis(pad[some], beside, 1).sum(axis=1)
        spread[rows] = (away.sum(axis=1) / np.maximum(w, 1e-300))[some]
    return x, sure, spread, whole


def _changes(g: _Lattice, A: list[_Row], Z: float, stop_anywhere: bool = False, cut: float = CUT):
    """The way back through the states, which gives the weight of every change of sound at every step.

    -> (pieces of the K + words rows of weights, see `_place`; ends [K]: the row that is each sound's end; at_once: the
    weight of the first sound being there from the first step; with cut = 0 the weight of every way to go on from a state
    entered at a step, a row per state).

    Rows 0..K-1 are the starts of the sounds, the rest the ends of the words. Inside a word a sound ends where the next starts.

    Nearly all of the weight of a state lies within half a second, so only the steps are worked out where it is at least `cut`
    of the whole: `A` tells how much there is of it, so what is left out is known to be less than that."""
    n, T = len(g), g.T
    K = max(g.states) + 1
    last = [g.states[j - 1] for j in range(1, n) if g.states[j] < 0]
    out_of = {k: K + i for i, k in enumerate(last)}
    pieces: list[list] = [[] for _ in range(K + len(last))]
    at_once = 0.0
    B: list = [None] * n
    left: list[list] = [[] for _ in range(n)]  # for each state the weight of leaving it: (first step, weights), all on the scale `log`
    logs = [0.0] * n
    for j in range(n - 1, 0, -1):
        stay, log = g.stay(j), logs[j]
        if stop_anywhere or j >= n - 2:
            left[j].append((T - 1, np.array([_exp(-log) * (stay.up[-1] if stay else 1.0)])))
        if not left[j]:
            continue
        lo, hi = min(a for a, _ in left[j]), max(a + len(x) for a, x in left[j])
        if len(left[j]) == 1:
            out = left[j][0][1]
        else:
            out = np.zeros(hi - lo)
            for a, x in left[j]:
                out[a - lo : a - lo + len(x)] += x
        left[j] = []
        share = A[j].log + g.level - Z  # log of what makes the product of a row of A and what comes after it a share of the whole
        b, start = _back(out, lo, stay, A[j].x, share + log, cut)
        if g.states[j] >= 0:
            b, log = _scaled(b, log, float(b[0] if stay is None else (b * stay.enter[start:hi]).max()))
        if j == 1 and start == 0:
            at_once = g.first * float(b[0]) * _exp(log + g.level - Z)
        if not cut:
            B[j] = _Row(np.append(b, np.zeros(T - hi)), log)
        if start == 0:  # nothing changes at the first step
            b, start = b[1:], 1
        kind, k = g.ways[j]
        for i, kind in ((j - 1, kind), (j - 2, "change"))[: 1 + g.skips(j)]:
            x = g.way(g.s, kind, k, start, hi) * b
            q = x * A[i].x[start - 1 : hi - 1]
            q *= _exp(A[i].log + log + g.level - Z)
            on = (q >= cut).nonzero()[0]
            if not len(on):
                continue
            a, e = int(on[0]), int(on[-1]) + 1
            q = (start + a, q[a:e])
            left[i].append((start + a - 1, x[a:e]))
            logs[i] = log
            if kind != "to_pause":
                pieces[k].append(q)
            if kind == "to_pause" or i == j - 2:
                pieces[out_of[k - 1]].append(q)
    return pieces, np.array([out_of.get(k, k + 1) for k in range(K)]), at_once, B


def _back(left: np.ndarray, lo: int, stay: _Stay | None, a: np.ndarray, share: float, cut: float) -> tuple[np.ndarray, int]:
    """`left`: the weight of leaving a state at the steps from `lo` on -> (b, start). b[i]: the weight of leaving it at
    step start + i or later.

    `a`: the weight of being in the state at every step; times b and exp(share) it is a share of the whole. The state is
    entered before `start` in less than `cut` of the whole."""
    top = hi = lo + len(left)
    found, c = [], 0.0
    for first in reversed(stay.cuts[:-1] if stay else [0]):
        if first >= hi:
            continue
        if top < hi:
            c *= stay.up[top - 1]
        if top > lo:
            at = max(first, lo)
            y = left[at - lo : top - lo][::-1].copy()
            y[0] += c
            np.add.accumulate(y, 0, None, y)
            found.append(y[::-1])
            c, top = float(y[-1]), at
        if top <= lo:
            at = first + int(a[first:top].searchsorted(cut / max(c * _exp(share), 1e-300)))
            found.append(np.full(top - at, c))
            top = at
            if top > first:
                break
    return np.concatenate(found[::-1]), top


def decode(s: Scores, word: Sequence[int]) -> Path | None:
    """Times for every sound, or None when the audio is too short to hold them."""
    solved = _solve(s, word)
    return solved and solved[0]


def _solve(s: Scores, word: Sequence[int], cut: float = CUT):
    """-> (times, the lattice, its forward rows, its backward rows), or None."""
    K, T = s.change.shape
    if T < 2:
        return None
    g = _Lattice(s, word)
    A = g.forward()
    Z = g.end(A)
    if not Z > NEG / 2:
        return None
    pieces, ends, _, B = _changes(g, A, Z, cut=cut)
    default = np.zeros(len(pieces))
    default[K:] = T
    x, sure, spread, _ = _place(pieces, default)
    return Path(x[:K] * STEP, x[ends] * STEP, sure[:K], spread[:K] * STEP, spread[ends] * STEP, Z), g, A, B


def decode_without(score: Callable[[Sequence[str | None], Sequence[int]], Scores], sounds: Sequence[str], word: Sequence[int], longest: int = 1):
    """-> (what `decode` gives, {(i, j): the log weight lost when words i to j - 1 are left out}) for every run of up to
    `longest` words, or None.

    `score(sounds, word)`: the networks' scores of a text on this audio; a sound None is a pause.
    A change of sound is scored from the two sounds on either side of it, so without a word only the
    changes next to the gap are new: the way up to them and the way on from them stay as they were."""
    solved = _solve(score(sounds, word), word, cut=0.0)
    if solved is None:
        return None
    path, g, A, B = solved
    K = len(sounds)
    begins = [k for k in range(K) if k == 0 or word[k] != word[k - 1]] + [K]
    n = len(begins) - 1
    runs = [(i, j) for i in range(n) for j in range(i + 1, min(i + longest, n) + 1) if j - i < n]
    if not runs:
        return path, {}
    first = set(begins)
    # for every run the three sounds before it and the three after it, side by side
    row: list[str | None] = []
    word_of: list[int] = []
    for i, j in runs:
        a, b = begins[i], begins[j]
        for k in (a - 3, a - 2, a - 1, b, b + 1, b + 2):
            word_of.append((word_of[-1] if word_of else 0) + (k in first or not 0 <= k < K))
            row.append(sounds[k] if 0 <= k < K else None)
    s = Scores(*score(row, word_of)[:3], np.zeros(1))
    at = {k: j for j, k in enumerate(g.states) if k >= 0}

    def on(a: _Row, kind: str, i: int, k: int) -> float:
        """Log weight of leaving `a` into sound k, by row i of the scores, and going on from there."""
        b = B[at[k]]
        return _log(float((a.x[:-1] * g.way(s, kind, i, 1, g.T) * b.x[1:]).sum())) + a.log + b.log + g.level

    lost = {}
    for i, run in enumerate(runs):
        a, b = begins[run[0]], begins[run[1]]
        before, after, later = 6 * i + 2, 6 * i + 3, 6 * i + 4
        gap = A[0]  # the pause before the first word
        left = None  # the sound before the gap, seen with its new neighbor
        if a:
            j = at[a - 1]
            if g.states[j - 1] < 0:
                over = A[j - 2] if j > 1 else None
                left = g.enter("from_pause", A[j - 1], s, before, over, 0.0 if over else 1.0)
            else:
                left = g.enter("change", A[j - 1], s, before)
            gap = g.enter("to_pause", left, s, after)
        if b < K:
            right = g.enter("from_pause", gap, s, after, left, 0.0 if left else 1.0)
            if b + 1 in first:
                pause = g.enter("to_pause", right, s, later)
                z = g.end([right, pause]) if b + 1 == K else np.logaddexp(on(pause, "from_pause", later, b + 1), on(right, "change", later, b + 1))
            else:
                z = on(right, "change", later, b + 1)
        else:
            z = g.end([left, gap])
        lost[run] = path.total - max(z, NEG)
    return path, lost


def spoken(s: Scores, path: Path) -> float:
    """The path's total without what its pauses scored: silence fits any text."""
    pause = np.concatenate([[0.0], np.cumsum(np.broadcast_to(s.pause, s.change.shape[1]), dtype=float)])
    at = lambda t: pause[np.clip(np.round(np.asarray(t) / STEP).astype(int), 0, len(pause) - 1)]
    silent = at(np.append(path.start, len(pause) * STEP)) - at(np.append(0.0, path.end))
    return path.total - float(silent.sum())


def free(s: Scores, spans: Sequence[tuple[float, float]]) -> Scores:
    """The scores with the pause made free in these spans (seconds), so that no word is held over them."""
    pause = np.array(np.broadcast_to(s.pause, s.change.shape[1]), dtype=float)
    for a, b in spans:
        here = slice(max(int(a / STEP), 0), max(int(b / STEP), 0))
        pause[here] = np.maximum(pause[here], FREE)
    return s._replace(pause=pause)


def without(s: Scores, spans: Sequence[tuple[float, float]]) -> Scores:
    """The scores for speech that the text does not have in these spans (seconds): the pause is free there and no word begins or ends."""
    if not len(spans):
        return s
    s = free(s, spans)
    edges = {name: np.array(getattr(s, name), dtype=float) for name in ("change", "to_pause", "from_pause")}
    for a, b in spans:
        for x in edges.values():
            x[:, max(int(a / STEP), 0) : max(int(b / STEP), 0)] = SHUT
    return s._replace(**edges)


def shortened(s: Scores, spans: Sequence[tuple[float, float]]) -> Scores:
    """The scores without the steps in these spans (seconds).

    `total` adds up every way to lay the words down. In twenty seconds of silence there are so many for words that were
    never said that together they look likely."""
    keep = np.ones(s.change.shape[1], bool)
    for a, b in spans:
        keep[max(int(a / STEP), 0) : max(int(b / STEP), 0)] = False
    if keep.all():
        return s
    return Scores(*(x[..., keep] for x in (s.change, s.to_pause, s.from_pause, np.broadcast_to(s.pause, len(keep)))))


def let_go(s: Scores, word: Sequence[int], path: Path) -> tuple[Path, Scores]:
    """Search again where a sound may have swallowed a noise.

    Holding a sound costs nothing however long, while a pause full of noise (laughter, a door, someone
    else) scores a little below zero at every step, so the sound beside it wins and spreads over it.
    Where a sound got more than HOLD, which none needs, the pause is made free there and the new path
    taken whole: the word may belong elsewhere, as when the recording says more than the text.
    Then every pause is made free. That can also send a word away that was well placed, so only
    words that shrink within the span they had, by more than MOVED, take their times from it."""
    for _ in range(2):
        held = np.flatnonzero(path.end - path.start > HOLD)
        if not len(held):
            break
        s = free(s, [(path.start[k], path.end[k] + STEP) for k in held])
        path = decode(s, word) or path
    s = s._replace(pause=np.maximum(s.pause, FREE))
    other = decode(s, word)
    if other is None:
        return path, s
    first, last = np.flatnonzero(np.diff(word, prepend=-1)), np.flatnonzero(np.diff(word, append=-1))
    of = np.repeat(np.arange(len(first)), last - first + 1)  # the word each sound is in, counted from 0
    left, right = other.start[first] - path.start[first], path.end[last] - other.end[last]  # what the word gives up at each end
    take = ((np.minimum(left, right) > -STEP) & (np.maximum(left, right) > MOVED))[of]
    edges = {name: np.where(take, getattr(other, name), getattr(path, name)) for name in Path._fields if name != "total"}
    low, high = path.start[first][of], path.end[last][of]
    edges.update(start=np.clip(edges["start"], low, high), end=np.clip(edges["end"], low, high))
    return path._replace(**edges), s


@functools.lru_cache(maxsize=None)
def _lengths() -> dict:
    return json.loads(resources.files("ciada").joinpath("data/lengths.json").read_text(encoding="utf-8"))


def length_scores(sounds: Sequence[str], path: Path) -> np.ndarray:
    """[K, LONGEST] log weight of every length of every sound, relative to the middle sound length in this recording."""
    t = _lengths()

    def usual(p: str):
        p = p.replace("ˈ", "").replace("ˌ", "")
        plain = "".join(c for c in unicodedata.normalize("NFD", p) if unicodedata.category(c)[0] == "L" and c not in "ʰʲʷˠˤ")
        return t["sounds"].get(p) or t["sounds"].get(plain) or t["sounds"].get(plain[:1]) or t["other"]

    middle = np.log(np.median(np.maximum(path.end - path.start, STEP)))
    x = np.log(np.arange(1, LONGEST + 1) * STEP) - middle
    m, sd = np.array([usual(p) for p in sounds]).T[:, :, None]
    return -0.5 * t["weight"] * ((x - m) / sd) ** 2


def with_lengths(s: Scores, word: Sequence[int], sounds: Sequence[str], path: Path) -> Path:
    """Place the edges again, this time also weighing how long each sound usually lasts.

    For noisy audio, where the changes between sounds are hard to hear. The margins stay those of the plain search."""
    K, T = s.change.shape
    G = np.exp(length_scores(sounds, path))
    la = np.logaddexp
    never = np.full(T + 1, NEG)
    pad = lambda a: np.append(a, 0.0)  # time T is the end of the audio
    first = [k == 0 or word[k] != word[k - 1] for k in range(K)] + [True]
    silent = np.concatenate([[0.0], np.cumsum(np.broadcast_to(s.pause, T), dtype=float)])

    # Over a long recording the scores spread by thousands, far more than one exponent holds. So the sum is taken
    # block by block, each measured from its own best score: a block is as long as the longest sound, 1.5 s.
    n = T // LONGEST + 1

    def last(e, g):  # entering at t - d and lasting d steps, summed over d
        x = np.full(n * LONGEST, NEG)
        x[: T + 1] = e
        x = x.reshape(n, LONGEST)
        top = x.max(axis=1)
        some = np.flatnonzero(top > NEG / 2)
        o = np.full((n + 1, 2, LONGEST), NEG)  # [the block it ends in, entered in the block before or in the same]
        if len(some):
            shifted = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.zeros(LONGEST - 1), g, np.zeros(LONGEST)]), LONGEST)[:, ::-1]
            with np.errstate(divide="ignore"):
                y = np.log(np.exp(x[some] - top[some, None]) @ shifted.T) + top[some, None]
            o[some, 1], o[some + 1, 0] = y[:, :LONGEST], y[:, LONGEST:]
        return np.append(NEG, np.maximum(la(o[:, 0], o[:, 1]), NEG).ravel()[:T])

    a_in, a_out = np.full((2, K, T + 1), NEG)
    a_pause = np.full((K + 1, T + 1), NEG)
    a_pause[0, 0] = 0.0
    for k in range(K):
        if k:
            a_in[k] = a_out[k - 1] + pad(s.change[k])
        else:
            a_in[k, 0] = 0.0
        if first[k]:
            q = la.accumulate(a_pause[k] - silent)
            a_in[k] = la(a_in[k], np.append(NEG, q[:-1]) + silent + pad(s.from_pause[k]))
        a_in[k, T] = NEG
        a_out[k] = last(a_in[k], G[k])
        if first[k + 1]:
            a_pause[k + 1] = a_out[k] + pad(s.to_pause[k + 1])
            a_pause[k + 1, T] = NEG
    Z = la(a_out[-1, T], la.reduce(a_pause[K, :T] + silent[T] - silent[:T]))
    if not Z > NEG / 2:
        return path

    b_in, b_out = np.full((2, K, T + 1), NEG)
    b_pause = never.copy()
    b_pause[:T] = silent[T] - silent[:T]
    for k in range(K - 1, -1, -1):
        if k == K - 1:
            b_out[k, T] = 0.0
        else:
            b_out[k] = pad(s.change[k + 1]) + b_in[k + 1]
        if first[k + 1]:
            into = pad(s.to_pause[k + 1]) + b_pause
            into[T] = NEG
            b_out[k] = la(b_out[k], into)
        b_in[k] = last(b_out[k][::-1], G[k])[::-1]
        if first[k]:
            c = la.accumulate((pad(s.from_pause[k]) + b_in[k] + silent)[::-1])[::-1]
            b_pause = np.append(c[1:], NEG) - silent

    def place(q):
        q = np.exp(np.minimum(q - Z, 0))
        g = int(np.convolve(q, np.ones(2 * REACH + 1), "same").argmax())
        a, b = max(0, g - REACH), min(T + 1, g + REACH + 1)
        return float((q[a:b] * np.arange(a, b)).sum() / max(q[a:b].sum(), 1e-9)) * STEP

    start = np.array([place(a_in[k] + b_in[k]) for k in range(K)])
    end = np.array([place(a_out[k] + b_out[k]) for k in range(K)])
    return path._replace(start=start, end=end)


class Partial(NamedTuple):
    """Where the sounds of a text lie in audio that may stop before the text does."""

    start: np.ndarray  # [K] seconds
    end: np.ndarray  # [K]
    started: np.ndarray  # [K] share of the weight in which sound k has begun by the end of the audio
    ended: np.ndarray  # [K] share in which it is over
    sure: np.ndarray  # [K] share of the weight of its end (once over) that lies within 20 ms of `end`


def decode_open(s: Scores, word: Sequence[int], penalty: float = OPEN_PENALTY) -> Partial | None:
    """Like `decode`, for audio that may end anywhere in the text: an alignment may stop in any sound.

    Left to itself the model runs ahead: at the end of the audio it packs in sounds that have
    not been said yet, a step each, because a change of sound usually scores above zero. Every
    sound entered therefore costs `penalty`. With the whole text in the audio that cost is the
    same for every alignment and changes nothing; here it makes an unsaid sound pay for itself.
    """
    K, T = s.change.shape
    if T < 2:
        return None
    g = _Lattice(s, word, penalty)
    A = g.forward()
    top = max(a.log for a in A)
    Z = g.level + top + _log(sum(g.at_end(a, g.stay(j)) * math.exp(a.log - top) for j, a in enumerate(A)))
    if not Z > NEG / 2:
        return None
    pieces, ends, at_once, _ = _changes(g, A, Z, stop_anywhere=True)
    x, near, _, done = _place(pieces, np.zeros(len(pieces)), least=1e-9)  # not the mean: with two likely places that is neither of them
    started = done[:K].copy()
    started[0] += at_once
    return Partial(x[:K] * STEP, x[ends] * STEP, np.minimum(started, 1.0), np.minimum(done[ends], 1.0), (near / np.maximum(done, 1e-9))[ends])
