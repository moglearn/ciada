"""From scores to times.

An alignment is the list of moments at which one sound changes into the next, with an optional
pause between words. Every such list gets a score (the sum of the scores of its changes), and
instead of taking the single best list the search weighs all of them: for each edge it finds
the time that keeps most of the weight within 20 ms. The same pass tells how spread out the
weight of an edge is, which is what the give-or-take ranges are read from.

Memory grows with (5 ms steps) x (sounds + words); `align` cuts long recordings into pieces
before they get here.
"""

from __future__ import annotations

import functools
import json
import math
import unicodedata
from importlib import resources
from typing import Callable, NamedTuple, Sequence

import numpy as np

from .network import Scores
from .speech import STEP

NEG = -1e9
RANGE = 400.0  # how far apart (as logarithms) the plain numbers of one stretch may lie
REACH = 4  # an edge collects the weight within +- 4 steps (20 ms); `_place` needs a power of two
UNSURE = 0.85  # below this mean sureness, sound lengths help place the edges
HOLD = 0.8  # seconds: a sound that lasts longer has probably swallowed something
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


class _Row(NamedTuple):
    """One state's weights at every step, as plain numbers: the true weight is x * exp(log)."""

    x: np.ndarray
    log: float


class _Stay:
    """Staying in a state: the running sum of the score of each step, cut where plain numbers would not hold its range."""

    def __init__(self, score: np.ndarray):
        q, steps = np.cumsum(score, dtype=float), len(score)
        cuts = [0]
        while cuts[-1] < steps:
            r = q[cuts[-1] :]
            wide = np.maximum.accumulate(r) - np.minimum.accumulate(r) > RANGE
            cuts.append(cuts[-1] + (max(int(wide.argmax()), 1) if wide[-1] else len(r)))
        self.parts = []  # (first step, end step, exp of the sum up to and with each step, one over that before each step)
        for a, b in zip(cuts, cuts[1:]):
            up = np.exp(q[a:b] - (q[a - 1] if a else 0.0))
            self.parts.append((a, b, up, 1.0 / np.concatenate([[1.0], up[:-1]])))

    def hold(self, x: np.ndarray, out: np.ndarray) -> None:
        """out[t] = weight of being in the state at step t, entered with weight x[s] at any step s up to t."""
        before = 0.0
        for a, b, up, down in self.parts:
            y = out[a:b]
            np.multiply(x[a:b], down, out=y)
            y[0] += before
            np.cumsum(y, out=y)
            y *= up
            before = y[-1]

    def leave(self, x: np.ndarray, out: np.ndarray) -> None:
        """out[t] = weight of being in the state at step t and leaving it after any step s from t on, with weight x[s]."""
        after = 0.0
        for a, b, up, down in reversed(self.parts):
            y = out[a:b]
            np.multiply(x[a:b], up, out=y)
            y[-1] += after * up[-1]
            np.cumsum(y[::-1], out=y[::-1])
            y *= down  # with the step t itself still in it: what entering at t brings
            after = y[0]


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
        begins = [k for k in range(K) if k == 0 or word[k] != word[k - 1]]  # pauses are only possible here and after the last sound
        self.change = np.exp(s.change, dtype=float)
        to_pause, from_pause = np.exp(s.to_pause[begins[1:] + [K]], dtype=float), np.exp(s.from_pause[begins], dtype=float)
        self.first = math.exp(-penalty)  # weight of the first sound being there from the first step
        if penalty:
            self.change *= np.exp(-penalty)
            from_pause *= np.exp(-penalty)
        pause = np.array(np.broadcast_to(s.pause, self.T), float)
        self.level = 0.0
        self.in_pause, self.in_sound = _Stay(pause), None  # None: at no cost
        worth = np.where(_silence(pause), pause, 0.0)
        if worth.sum() > RANGE / 2:
            self.level = float(worth.sum())
            self.in_pause, self.in_sound = _Stay(pause - worth), _Stay(-worth)
        self.states: list[int] = []
        self.one: list = []  # weight, at every step, of entering a state from the state before it
        self.two: list = []  # the same over a pause that is not there
        begin = {k: i for i, k in enumerate(begins)}
        for k in range(K):
            if k in begin:
                i = begin[k]
                self.states += [-1, k]
                self.one += [to_pause[i - 1] if k else None, from_pause[i]]
                self.two += [None, self.change[k] if k else None]
            else:
                self.states.append(k)
                self.one.append(self.change[k])
                self.two.append(None)
        self.states.append(-1)
        self.one.append(to_pause[-1])
        self.two.append(None)

    def __len__(self) -> int:
        return len(self.states)

    def begin(self) -> _Row:
        """The pause before the first word, held from the first step."""
        x = np.zeros(self.T)
        x[0] = 1.0
        out = np.empty(self.T)
        self.in_pause.hold(x, out)
        return _scaled(out, 0.0, float(out.max()))

    def enter(self, pause: bool, before: _Row, one: np.ndarray, over: _Row | None = None, two: np.ndarray | None = None, first: float = 0.0, out=None) -> _Row:
        """Being in a state, entered from the state before it or from the one before that; `first`: weight at the first step."""
        x = np.empty(self.T) if out is None else out
        np.multiply(before.x[:-1], one[1:], out=x[1:])
        x[0] = first
        if two is not None:
            x[1:] += over.x[:-1] * (two[1:] * _exp(over.log - before.log))
        stay = self.in_pause if pause else self.in_sound
        if stay is None:
            np.cumsum(x, out=x)
            return _scaled(x, before.log, float(x[-1]))
        stay.hold(x, x)
        return _scaled(x, before.log, float(x.max()))

    def forward(self, keep: bool = True) -> list[_Row]:
        """Weight of every way to be in a state at a step (the last two states only, unless `keep`)."""
        A = np.empty((len(self) if keep else 3, self.T))
        rows = [self.begin()]
        for j in range(1, len(self)):
            two = self.two[j]
            at_once = self.first * math.exp(-rows[-1].log) if j == 1 else 0.0  # the first sound may be there from the first step
            rows.append(self.enter(self.states[j] < 0, rows[-1], self.one[j], rows[-2] if two is not None else None, two, at_once, A[j % len(A)]))
            if not keep:
                rows = rows[-2:]
        return rows

    def end(self, rows: list[_Row]) -> float:
        """Log of the weight of all alignments that reach the last sound or the pause after it."""
        a, b = rows[-2], rows[-1]
        return self.level + b.log + _log(float(b.x[-1]) + float(a.x[-1]) * _exp(a.log - b.log))

    def backward(self, stop_anywhere: bool = False, visit=None) -> list[_Row]:
        """Weight of every way to go on from a state, itself entered at a step (so with that step's own weight in a pause).

        `visit(j, row)` is called with each state's row as soon as it is there."""
        n = len(self)
        B = np.empty((n, self.T))
        rows: list = [None] * (n + 2)
        for j in range(n - 1, -1, -1):
            x = B[j]
            x[-1] = 1.0 if stop_anywhere or j >= n - 2 else 0.0
            log = 0.0
            if j == n - 1:
                x[:-1] = 0.0
            else:
                after = rows[j + 1]
                np.multiply(after.x[1:], self.one[j + 1][1:], out=x[:-1])
                log = after.log
                if j + 2 < n and self.two[j + 2] is not None:
                    over = rows[j + 2]
                    x[:-1] += over.x[1:] * (self.two[j + 2][1:] * _exp(over.log - log))
                x[-1] *= _exp(-log)
            stay = self.in_pause if self.states[j] < 0 else self.in_sound
            if stay is None:
                np.cumsum(x[::-1], out=x[::-1])
                rows[j] = _scaled(x, log, float(x[0]))
            else:
                stay.leave(x, x)
                rows[j] = _scaled(x, log, float(x.max()))
            if visit is not None:
                visit(j, rows[j])
        return rows[:n]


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


def _place(q: np.ndarray, default: np.ndarray, least: float = 0.01):
    """[edges, steps] weight of every edge at every step -> its time in steps, the share of the weight
    within REACH of it, and the mean distance of the weight from it. An edge with no more weight than `least` gets its default."""
    n, T = q.shape
    if n * T > 1_000_000 and n > 1:  # a part at a time, for the memory
        k = max(1, 500_000 // T)
        return tuple(np.concatenate(x) for x in zip(*(_place(q[i : i + k], default[i : i + k], least) for i in range(0, n, k))))
    w = q.sum(axis=1)
    pad = np.zeros((n, T + 2 * REACH))
    pad[:, REACH:-REACH] = q
    near = pad
    size = 1
    while 2 * size <= 2 * REACH + 1:  # sums over 2, 4, 8 steps, then over all 2 REACH + 1
        near = near[:, : near.shape[1] - size] + near[:, size:]
        size *= 2
    near = near[:, :T] + pad[:, 2 * REACH :]
    g = near.argmax(axis=1)
    row = np.arange(n)
    at = g[:, None] + np.arange(-REACH, REACH + 1)
    inside = pad[row[:, None], at + REACH]
    x = (inside * at).sum(axis=1) / np.maximum(inside.sum(axis=1), 1e-9)
    sure = near[row, g]
    away = np.abs(np.arange(T) - x[:, None])
    away *= q
    spread = away.sum(axis=1) / np.maximum(w, 1e-9)
    none = w <= least
    return np.where(none, default, x), np.where(none, 1.0, sure), np.where(none, 0.0, spread)


def _changes(g: _Lattice, A: list[_Row], Z: float, stop_anywhere: bool = False):
    """-> (q [K + words, steps]: the weight of every change of sound at every step; ends [K]: the row of q that is each
    sound's end; at_once: the weight of the first sound being there from the first step; the backward rows).

    Rows 0..K-1 are the starts of the sounds, the rest the ends of the words. Inside a word a sound ends where the next starts."""
    K, T = max(g.states) + 1, g.T
    last = [g.states[j - 1] for j in range(1, len(g)) if g.states[j] < 0]
    out_of = {k: K + i for i, k in enumerate(last)}
    q = np.zeros((K + len(last), T))
    at_once = 0.0

    def weight(a: _Row, way: np.ndarray, b: _Row) -> np.ndarray:
        x = a.x[:-1] * way[1:]
        x *= b.x[1:]
        x *= _exp(a.log + b.log + g.level - Z)
        return x

    def visit(j: int, b: _Row) -> None:
        nonlocal at_once
        if j == 0:
            return
        if j == 1:
            at_once = g.first * float(b.x[0]) * _exp(b.log + g.level - Z)
        k = g.states[j]
        x = weight(A[j - 1], g.one[j], b)
        if k < 0:
            q[out_of[g.states[j - 1]], 1:] += x
            return
        q[k, 1:] = x
        if g.two[j] is not None:
            x = weight(A[j - 2], g.two[j], b)
            q[k, 1:] += x
            q[out_of[k - 1], 1:] += x

    B = g.backward(stop_anywhere, visit)
    return q, np.array([out_of.get(k, k + 1) for k in range(K)]), at_once, B


def decode(s: Scores, word: Sequence[int]) -> Path | None:
    """Times for every sound, or None when the audio is too short to hold them."""
    solved = _solve(s, word)
    return solved and solved[0]


def _solve(s: Scores, word: Sequence[int]):
    """-> (times, the lattice, its forward rows, its backward rows), or None."""
    K, T = s.change.shape
    if T < 2:
        return None
    g = _Lattice(s, word)
    A = g.forward()
    Z = g.end(A)
    if not Z > NEG / 2:
        return None
    q, ends, _, B = _changes(g, A, Z)
    default = np.zeros(len(q))
    default[K:] = T
    x, sure, spread = _place(q, default)
    return Path(x[:K] * STEP, x[ends] * STEP, sure[:K], spread[:K] * STEP, spread[ends] * STEP, Z), g, A, B


def decode_without(score: Callable[[Sequence[str | None], Sequence[int]], Scores], sounds: Sequence[str], word: Sequence[int], longest: int = 1):
    """-> (what `decode` gives, {(i, j): the log weight lost when words i to j - 1 are left out}) for every run of up to
    `longest` words, or None.

    `score(sounds, word)`: the networks' scores of a text on this audio; a sound None is a pause.
    A change of sound is scored from the two sounds on either side of it, so without a word only the
    changes next to the gap are new: the way up to them and the way on from them stay as they were."""
    solved = _solve(score(sounds, word), word)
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
    way = lambda x, k: np.exp(x[k], dtype=float)

    def on(a: _Row, x: np.ndarray, k: int) -> float:
        """Log weight of leaving `a` into sound k and going on from there."""
        b = B[at[k]]
        return _log(float((a.x[:-1] * x[1:] * b.x[1:]).sum())) + a.log + b.log + g.level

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
                left = g.enter(False, A[j - 1], way(s.from_pause, before), over, None if over is None else way(s.change, before), 0.0 if over else math.exp(-A[0].log))
            else:
                left = g.enter(False, A[j - 1], way(s.change, before))
            gap = g.enter(True, left, way(s.to_pause, after))
        if b < K:
            right = g.enter(False, gap, way(s.from_pause, after), left, None if left is None else way(s.change, after), 0.0 if left else math.exp(-gap.log))
            straight = way(s.change, later) if b + 1 < K else None
            if b + 1 in first:
                pause = g.enter(True, right, way(s.to_pause, later))
                z = g.end([right, pause]) if b + 1 == K else np.logaddexp(on(pause, way(s.from_pause, later), b + 1), on(right, straight, b + 1))
            else:
                z = on(right, straight, b + 1)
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

    def last(e, g):  # entering at t - d and lasting d steps, summed over d
        top = e.max()
        x = np.convolve(np.exp(np.maximum(e - top, -650)), g)[: T + 1]
        o = never.copy()
        o[1:] = np.log(np.maximum(x[:-1], 1e-290)) + top
        return o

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
    Z = g.level + top + _log(sum(float(a.x[-1]) * math.exp(a.log - top) for a in A))
    if not Z > NEG / 2:
        return None
    q, ends, at_once, _ = _changes(g, A, Z, stop_anywhere=True)
    x, near, _ = _place(q, np.zeros(len(q)), least=1e-9)  # not the mean: with two likely places that is neither of them
    done = q.sum(axis=1)
    started = done[:K].copy()
    started[0] += at_once
    return Partial(x[:K] * STEP, x[ends] * STEP, np.minimum(started, 1.0), np.minimum(done[ends], 1.0), (near / np.maximum(done, 1e-9))[ends])
