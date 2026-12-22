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
import unicodedata
from importlib import resources
from typing import NamedTuple, Sequence

import numpy as np

from .network import Scores
from .speech import STEP

NEG = -1e9
REACH = 4  # an edge collects the weight within +- 4 steps (20 ms)
UNSURE = 0.85  # below this mean sureness, sound lengths help place the edges
LONGEST = 300  # steps (1.5 s) a sound may last when its length counts
OPEN_PENALTY = 5.0  # what entering a sound costs when the audio may stop before the text does


class Path(NamedTuple):
    start: np.ndarray  # [K] seconds
    end: np.ndarray  # [K]
    sure: np.ndarray  # [K] share of the weight of a sound's start that lies within 20 ms of it
    start_spread: np.ndarray  # [K] mean distance (seconds) of that weight from the chosen time
    end_spread: np.ndarray  # [K]
    total: float  # log of the summed weight of all alignments


def _lattice(s: Scores, word: Sequence[int]):
    """The states in order (a pause, -1, before every word and after the last, and the sounds), and for each
    the score at every step of entering it: `one` from the state before, `two` over a pause that is not there."""
    states: list[int] = []
    one: list = []
    two: list = []

    def add(state, enter, skip=None):
        states.append(state)
        one.append(enter)
        two.append(skip)

    K = s.change.shape[0]
    for k in range(K):
        if k == 0 or word[k] != word[k - 1]:
            add(-1, s.to_pause[k] if k else None)
            add(k, s.from_pause[k], s.change[k] if k else None)
        else:
            add(k, s.change[k])
    add(-1, s.to_pause[K])
    return states, one, two


def _running(x: np.ndarray, out: np.ndarray) -> None:
    """out[t] = log of the sum of exp(x[0..t]). As one sum of plain numbers, a third of the cost of
    np.logaddexp.accumulate; steps too far below the largest to be plain numbers go through that instead."""
    top = x.max()
    if not top > NEG / 2:
        out[:] = np.logaddexp.accumulate(x)
        return
    c = np.cumsum(np.exp(x - top))
    low = int(np.searchsorted(c, 1e-280))
    early = np.logaddexp.accumulate(x[:low]) if low else None
    np.log(c[low:], out=out[low:])
    out[low:] += top
    if low:
        out[:low] = early


def _forward(states, one, two, quiet: np.ndarray, keep: bool = True):
    """-> ([states, T] log weight of every way to be in a state at a step, log of the weight of them all).

    A state is worked out for all steps at once: once entered, it is held at no cost (a sound) or at
    the summed score of staying in a pause, `quiet`, so holding it is a running sum."""
    la = np.logaddexp
    n, T = len(states), len(quiet)
    A = np.full((n, T) if keep else (3, T), NEG)
    A[0] = quiet
    A[1, 0] = 0.0
    for j in range(1, n):
        a, before, two_before = (A[j], A[j - 1], A[j - 2]) if keep else (A[j % 3], A[(j - 1) % 3], A[(j - 2) % 3])
        x = before[:-1] + one[j][1:]
        if two[j] is not None:
            la(x, two_before[:-1] + two[j][1:], out=x)
        if states[j] < 0:
            a[0] = NEG
            _running(x - quiet[:-1], a[1:])
            a[1:] += quiet[1:]
        else:
            a[0] = 0.0 if j == 1 else NEG
            a[1:] = x
            _running(a, a)
    last, before = (A[-1], A[-2]) if keep else (A[(n - 1) % 3], A[(n - 2) % 3])
    return A, float(la(last[-1], before[-1]))


def _backward(states, one, two, quiet: np.ndarray, last: np.ndarray):
    """-> (B, into, over): log weight of every way to go on from a state, given `last`, that of stopping in each;
    into[j][t] and over[j][t]: of moving into state j at step t + 1, from the state before or over a pause, and going on."""
    la = np.logaddexp
    n, T = len(states), len(quiet)
    B = np.full((n, T), NEG)
    B[:, -1] = last
    into: list = [None] * (n + 2)
    over: list = [None] * (n + 2)
    step = np.diff(quiet)
    for j in range(n - 1, -1, -1):
        b = B[j]
        if into[j + 1] is not None:
            b[:-1] = into[j + 1]
        if over[j + 2] is not None:
            la(b[:-1], over[j + 2], out=b[:-1])
        if states[j] < 0:
            b += quiet
            _running(b[::-1], b[::-1])
            b -= quiet
        else:
            _running(b[::-1], b[::-1])
        if j:
            x = b[1:] + step if states[j] < 0 else b[1:]
            into[j] = x + one[j][1:]
            if two[j] is not None:
                over[j] = x + two[j][1:]
    return B, into, over


def _quiet(s: Scores) -> np.ndarray:
    return np.cumsum(np.broadcast_to(s.pause, s.change.shape[1]), dtype=float)


def total(s: Scores, word: Sequence[int]) -> float:
    """Log of the summed weight of every alignment of these sounds to this audio: how well the text fits."""
    return _forward(*_lattice(s, word), _quiet(s), keep=False)[1]


def decode(s: Scores, word: Sequence[int]) -> Path | None:
    """Times for every sound, or None when the audio is too short to hold them."""
    states, one, two = _lattice(s, word)
    T, n = s.change.shape[1], len(states)
    if T < 2:
        return None
    quiet = _quiet(s)
    A, Z = _forward(states, one, two, quiet)
    if not Z > NEG / 2:
        return None
    last = np.full(n, NEG)
    last[-2:] = 0
    _, into, over = _backward(states, one, two, quiet, last)

    def entering(j: int, skip: bool) -> np.ndarray:
        """Weight, at each step, of entering state j from the state before it (or from two before, over a pause)."""
        q = np.zeros(T)
        x = (over if skip else into)[j]
        if x is not None:
            q[1:] = np.exp(np.minimum(A[j - 2 if skip else j - 1, :-1] + x - Z, 0))
        return q

    grid = np.arange(T) * STEP
    kernel = np.ones(2 * REACH + 1)

    def place(q, default):
        if q.sum() <= 0.01:
            return default, 1.0, 0.0
        near = np.convolve(q, kernel, "same") if T >= len(kernel) else q
        g = int(near.argmax())
        a, b = max(0, g - REACH), min(T, g + REACH + 1)
        x = float((q[a:b] * np.arange(a, b)).sum() / max(q[a:b].sum(), 1e-9)) * STEP
        return x, float(near[g]), float((q * np.abs(grid - x)).sum() / q.sum())

    K = s.change.shape[0]
    out = np.zeros((5, K))
    for j, k in enumerate(states):
        if k < 0:
            continue
        out[0, k], out[2, k], out[3, k] = place(entering(j, False) + entering(j, True), 0.0)
        out[1, k], _, out[4, k] = place(entering(j + 1, False) + entering(j + 2, True), T * STEP)  # into a pause, or over it
    return Path(out[0], out[1], out[2], out[3], out[4], Z)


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
    pad = lambda a: np.append(a, 0.0)  # noqa: E731 - time T is the end of the audio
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


def decode_open(s: Scores, word: Sequence[int], penalty: float = OPEN_PENALTY) -> Partial | None:
    """Like `decode`, for audio that may end anywhere in the text: an alignment may stop in any sound.

    Left to itself the model runs ahead: at the end of the audio it packs in sounds that have
    not been said yet, a step each, because a change of sound usually scores above zero. Every
    sound entered therefore costs `penalty`. With the whole text in the audio that cost is the
    same for every alignment and changes nothing; here it makes an unsaid sound pay for itself.
    """
    states, one, two = _lattice(s, word)
    T, n = s.change.shape[1], len(states)
    if T < 2:
        return None
    for j, k in enumerate(states):
        if k >= 0:
            one[j] = one[j] - penalty
            two[j] = None if two[j] is None else two[j] - penalty
    quiet = _quiet(s)
    A, _ = _forward(states, one, two, quiet)
    Z = float(np.logaddexp.reduce(A[:, -1]))
    if not Z > NEG / 2:
        return None
    B, into, over = _backward(states, one, two, quiet, np.zeros(n))

    def weight(j: int, x) -> np.ndarray:
        q = np.zeros(T)
        if x is not None:
            q[1:] = np.exp(np.minimum(A[j, :-1] + x - Z, 0))
        return q

    def entering(j: int) -> np.ndarray:
        return weight(j - 1, into[j]) + weight(j - 2, over[j])

    grid = np.arange(T) * STEP
    K = s.change.shape[0]
    out = np.zeros((4, K))
    for j, k in enumerate(states):
        if k < 0:
            continue
        q = entering(j)
        w = q.sum()
        if j <= 1:  # the first sound may also simply be there from the first step
            w += float(np.exp(min(A[j, 0] + B[j, 0] - Z, 0)))
        out[0, k], out[2, k] = (q * grid).sum() / max(q.sum(), 1e-9), min(w, 1.0)
        q = entering(j + 1)
        if j + 2 < n and states[j + 1] < 0:  # over a pause that is not there
            q = q + weight(j, over[j + 2])
        out[1, k], out[3, k] = (q * grid).sum() / max(q.sum(), 1e-9), min(q.sum(), 1.0)
    return Partial(out[0], out[1], out[2], out[3])

