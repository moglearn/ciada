"""Letting the recording decide what the text leaves open.

Everything here works on `log_probs`: the speech model's output, one row per 20 ms frame and one
column per unit, column 0 being "no sound" (blank). `units` is a function from a sound (an IPA
string) to the list of column numbers that spell it; the caller supplies it, so this module
knows nothing about any particular model.
"""

from __future__ import annotations

import bisect
import math
from typing import Callable, Sequence

import numpy as np

from .arabic import is_vowel

Units = Callable[[str], Sequence[int]]

_NEG = -1e30
FRAME = 0.02  # seconds between frames
FIRST_FRAME = 0.035  # center of frame 0


def _normalized(log_probs: np.ndarray) -> np.ndarray:
    lp = np.asarray(log_probs, dtype=np.float64)
    return lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)


def ctc_log_prob(log_probs: np.ndarray, ids: Sequence[int]) -> float:
    """Log probability that the frames say exactly this unit sequence (CTC forward pass)."""
    n, frames = len(ids), len(log_probs)
    if n == 0:
        return float(log_probs[:, 0].sum())
    if frames < n:
        return _NEG
    ext = np.zeros(2 * n + 1, dtype=int)
    ext[1::2] = ids
    may_skip = np.zeros(2 * n + 1, dtype=bool)  # a blank between two different units is optional
    may_skip[3::2] = ext[3::2] != ext[1:-2:2]
    alpha = np.full(2 * n + 1, _NEG)
    alpha[0] = log_probs[0, 0]
    alpha[1] = log_probs[0, ext[1]]
    for t in range(1, frames):
        nxt = alpha.copy()
        nxt[1:] = np.logaddexp(nxt[1:], alpha[:-1])
        nxt[2:] = np.where(may_skip[2:], np.logaddexp(nxt[2:], alpha[:-2]), nxt[2:])
        alpha = nxt + log_probs[t, ext]
    return float(np.logaddexp(alpha[-1], alpha[-2]))


def heard_units(log_probs: np.ndarray) -> list[int]:
    """The model's own quick read of the recording: best unit per frame, repeats and blanks removed."""
    best = np.asarray(log_probs).argmax(axis=1)
    out: list[int] = []
    for t, u in enumerate(best):
        if u != 0 and (t == 0 or u != best[t - 1]):
            out.append(int(u))
    return out


def _frame_span(start: float, end: float, n_frames: int, pad_left: int = 2, pad_right: int = 3):
    a = max(0, int((start - FIRST_FRAME) / FRAME) - pad_left)
    b = min(n_frames, int(np.ceil((end - FIRST_FRAME) / FRAME)) + pad_right)
    return a, max(b, a + 1)


def insert_vowels(
    words: Sequence[Sequence[str]],
    spans: Sequence[tuple[float, float]],
    log_probs: np.ndarray,
    units: Units,
    *,
    candidates: Sequence[str] = ("a", "i", "u"),
    cost: float = 1.0,
) -> list[list[str]]:
    """Add the short vowels a script does not write.

    words: the sounds of each word as read from the spelling (see `arabic.read_arabic_script`).
    spans: a rough (start, end) in seconds for each word, from a first alignment of `words`.
    Between two consonants inside a word, each candidate vowel is tried; it is kept when the
    recording's score for the word improves by more than `cost`.
    """
    lp = _normalized(log_probs)
    ids = lambda sounds: [u for s in sounds for u in units(s)]
    out: list[list[str]] = []
    for sounds, (start, end) in zip(words, spans):
        a, b = _frame_span(start, end, len(lp))
        window = lp[a:b]
        cur = list(sounds)
        i = 0
        while i + 1 < len(cur):
            if not is_vowel(cur[i]) and not is_vowel(cur[i + 1]):
                best_score, best_vowel = ctc_log_prob(window, ids(cur)), None
                for v in candidates:
                    score = ctc_log_prob(window, ids(cur[: i + 1] + [v] + cur[i + 1 :])) - cost
                    if score > best_score:
                        best_score, best_vowel = score, v
                if best_vowel is not None:
                    cur.insert(i + 1, best_vowel)
                    i += 1
            i += 1
        out.append(cur)
    return out


def _say_which(log_probs: np.ndarray, segments: Sequence[Sequence[Sequence[int]]], less_likely: float = 0.0) -> tuple[list[int], list[tuple[int, int]], float]:
    """Which way each segment was said. segments: for each, its ways as unit sequences (one may be empty).

    One pass over a graph that holds every way of every segment side by side, so the cost grows with
    the number of ways and not with the number of their combinations.
    less_likely: what a way costs for each place it stands behind the first, up to five.
    -> (the way taken per segment, its first and last row, the score of the best path); two empty lists if the audio is too short
    """
    unit: list[int] = []
    first: list[int] = []  # state is the first of its way
    seg: list[int] = []
    way: list[int] = []
    twice: list[bool] = []  # may be entered from two states back, over a blank that is not there
    ends: list[list[int]] = []
    blank: list[int] = []  # the state for silence after segment p - 1 (0: before the first)

    def add(u, f, p, w, t=False):
        unit.append(u), first.append(f), seg.append(p), way.append(w), twice.append(t)
        return len(unit) - 1

    blank.append(add(0, False, -1, 0))
    for p, ways in enumerate(segments):
        last = []
        for w, ids in enumerate(ways):
            for k, u in enumerate(ids):
                if k:
                    add(0, False, p, w)
                s = add(int(u), k == 0, p, w, k > 0 and ids[k - 1] != u)
            if len(ids):
                last.append(s)
        ends.append(last)
        blank.append(add(0, False, p, -1))
    n, P = len(unit), len(segments)
    unit_, F = np.array(unit), np.flatnonzero(first)
    F_seg = np.array(seg)[F]
    J = np.array(blank)
    inner = np.array([not f and s not in set(blank) for s, f in enumerate(first)])
    two = np.array(twice)
    E = [np.array(e, int) for e in ends]
    behind = np.array([less_likely * min(way[f], 5) for f in F], np.float32)
    empty = [next((w for w, ids in enumerate(ways) if not len(ids)), None) for ways in segments]
    lp = np.asarray(log_probs, np.float32)[:, unit_]
    T = len(lp)
    A = np.full((T, n), -1e9, np.float32)
    enter = np.full((T + 1, P + 1), -1e9, np.float32)  # enter[t, p]: best score at row t - 1 of having said all before segment p
    leave = np.full((T + 1, P), -1e9, np.float32)
    enter[0, 0] = 0.0
    for p in range(P):
        if empty[p] is not None:
            leave[0, p] = enter[0, p + 1] = enter[0, p]
        else:
            break
    a = np.full(n, -1e9, np.float32)
    J0, J_ = int(J[0]), J[1:]
    step, leap = np.where(inner, 0, -np.inf).astype(np.float32)[1:], np.where(two, 0, -np.inf).astype(np.float32)[2:]
    whole = P > 0 and all(w is None for w in empty)  # no way is empty: all segments at once
    if whole:
        E_all, E_at = np.concatenate(E), np.cumsum([0] + [len(e) for e in E[:-1]])
    for t in range(T):
        b = A[t]
        np.add(a[:-1], step, out=b[1:])
        np.maximum(b, a, out=b)
        np.maximum(b[2:], a[:-2] + leap, out=b[2:])
        b[F] = np.maximum(b[F], enter[t, F_seg] - behind)
        b[J_] = np.maximum(b[J_], leave[t])
        if t == 0:
            b[J0] = 0.0
        b += lp[t]
        a = b
        enter[t + 1, 0] = a[J0]
        if whole:
            leave[t + 1] = np.maximum.reduceat(a[E_all], E_at)
            np.maximum(leave[t + 1], a[J_], out=enter[t + 1, 1:])
            continue
        for p in range(P):
            v = a[E[p]].max() if len(E[p]) else -1e9
            if empty[p] is not None:
                v = max(v, enter[t + 1, p])
            leave[t + 1, p] = v
            enter[t + 1, p + 1] = max(v, a[J[p + 1]])
    total = float(enter[T, P])
    if not total > -1e8:
        return [], [], total
    taken, rows = [0] * P, [(0, 0)] * P
    p, t = P, T  # having said everything before segment p, at row t - 1
    while p > 0:  # walk back, one segment at a time
        s = J[p]
        if A[t - 1, s] >= leave[t, p - 1] if t else False:  # silence after it
            while t > 1 and A[t - 2, s] >= leave[t - 1, p - 1]:
                t -= 1
            t -= 1
        p -= 1
        if t == 0 or empty[p] is not None and leave[t, p] == enter[t, p] and not (len(E[p]) and A[t - 1, E[p]].max() >= leave[t, p]):
            taken[p], rows[p] = empty[p] if empty[p] is not None else 0, (t, t)
            continue
        s, end = int(E[p][A[t - 1, E[p]].argmax()]), t
        taken[p] = way[s]
        while True:  # back through its states until its first is entered
            t -= 1  # s is held at row t
            best, to = (A[t - 1, s] if t else -1e9), s
            if first[s]:
                if enter[t, p] - less_likely * min(way[s], 5) >= best:
                    break
            else:
                if t and A[t - 1, s - 1] > best:
                    best, to = A[t - 1, s - 1], s - 1
                if t and two[s] and A[t - 1, s - 2] > best:
                    best, to = A[t - 1, s - 2], s - 2
            s = to
        rows[p] = (t, end)
    return taken, rows, total


LESS_LIKELY = 0.5  # what a way costs for each place it stands behind the likeliest
HUSHED = 2.5  # taken off "no sound" when settling: the speech model was trained on text without its numbers and goes quiet on them
SPARSE = 12  # rows with fewer sounds than words in them above which the model is taken to have gone quiet
NEAR = 3  # plain words between two open ones that are still settled together
SOLID = 3  # sounds in a row that must match for a place in the text to be tied to a place in the audio


class _Tied:
    """The sounds of the text matched to the sounds heard, so a doubtful word is looked for near its neighbors and not in the whole recording."""

    def __init__(self, words: Sequence[Sequence[int]], log_probs: np.ndarray):
        from ..long import heard, match  # the rough line-up is the one long recordings use

        self.at = [0]
        self.text: list[int] = []
        for w in words:
            self.text += w
            self.at.append(len(self.text))
        self.rows = len(log_probs)
        self.heard = heard(log_probs)
        self.pairs = pairs = match(self.text, [h[0] for h in self.heard])
        self.solid = [p for q, p in enumerate(pairs) if q + SOLID <= len(pairs) and pairs[q + SOLID - 1] == (p[0] + SOLID - 1, p[1] + SOLID - 1)]

    def around(self, first: int, last: int) -> tuple[int, int, int, int]:
        """Text sounds [i0, i1) and rows [r0, r1) from the nearest sure match before word `first` to the one after word `last` - 1."""
        a, b = self.at[first], self.at[last]
        i0 = r0 = 0
        i1, r1 = len(self.text), self.rows
        before, after = bisect.bisect_right(self.solid, (a - SOLID, self.rows)) - 1, bisect.bisect_left(self.solid, (b, 0))
        if before >= 0:
            i, j = self.solid[before]
            i0, r0 = i, self.heard[j][1]
        if after < len(self.solid):
            i, j = self.solid[after]
            i1, r1 = i + SOLID, self.heard[j + SOLID - 1][2] + 1
        return i0, i1, r0, r1


def settle(
    words: Sequence[Sequence[str] | None],
    ways: dict[int, Sequence[Sequence[Sequence[str]]]],
    log_probs: np.ndarray,
    units: Units,
) -> list[list[str] | None]:
    """Pick the way each open word was said.

    words: the sounds of every word; for an open one its likeliest way, None where no reader could read it.
    ways: word index -> its parts, each a list of ways, each a list of sounds (see `numbers.readings`).
    """
    out = [list(w) if w is not None else None for w in words]
    if not ways:
        return out
    lp = np.asarray(log_probs)
    ids = lambda sounds: [u for s in sounds for u in units(s)]
    tied = _Tied([ids(w or []) for w in out], lp)
    text, at = tied.text, tied.at
    groups: list[list[int]] = []
    for k in sorted(ways):
        if groups and k - groups[-1][-1] <= NEAR + 1:
            groups[-1].append(k)
        else:
            groups.append([k])
    for group in groups:
        a, b = at[group[0]], at[group[-1] + 1]
        i0, i1, r0, r1 = tied.around(group[0], group[-1] + 1)
        if r1 - r0 > 3000 or r1 <= r0:  # nothing near it was recognized: keep the likeliest
            continue
        segments, owner = [[text[i0:a]]], [-1]
        for k in range(group[0], group[-1] + 1):
            for part in ways[k] if k in ways else [[out[k] or []]]:
                segments.append([ids(w) for w in part])
                owner.append(k)
        segments.append([text[b:i1]])
        owner.append(-1)
        window = lp[r0:r1].astype(np.float32)
        window = window - np.logaddexp.reduce(window, axis=1, keepdims=True)
        window[:, 0] -= HUSHED
        taken, rows, total = _say_which(window, segments, LESS_LIKELY)
        if not taken:
            continue
        said: dict[int, list[str]] = {k: [] for k in group}
        count = dict.fromkeys(group, 0)
        for s, k in enumerate(owner):
            if k in ways:
                said[k] += ways[k][count[k]][taken[s]]
                count[k] += 1
        for k in group:
            out[k] = said[k]
    return share_silent(out, ways)


def share_silent(words: list, ways) -> list:
    """An open word with nothing of its own said (the last zeros of "5 000 000") takes half the sounds of the word before it, or after."""
    for k in sorted(ways):
        if words[k] is not None and not words[k]:
            for o in (k - 1, k + 1):
                if 0 <= o < len(words) and words[o] and len(words[o]) > 1:
                    half = (len(words[o]) + 1) // 2
                    words[o], words[k] = (words[o][:half], words[o][half:]) if o < k else (words[o][half:], words[o][:half])
                    break
            else:
                words[k] = None
    return words


MOST_ROWS = 500  # rows (10 s) a word is looked for in
PROVEN = 2.0  # how much better (logarithm) the recording must fit another way of saying a word than the usual one
CLOSE = 6  # rows added on both sides of where a sound must be, going by the matches next to it, when looking for any trace of it


def _fits(log_probs: np.ndarray, texts: Sequence[Sequence[int]]) -> list[float]:
    """`ctc_log_prob` of several texts of nearly the same length at once, in plain numbers; -inf where they do not reach."""
    n, longest = np.array([len(t) for t in texts]), max(map(len, texts))
    ext = np.zeros((len(texts), 2 * longest + 1), int)
    for row, t in zip(ext, texts):
        row[1 : 2 * len(t)][::2] = t
    may_skip = np.zeros((len(texts), 2 * longest - 1))  # a blank between two different units is optional
    may_skip[:, 1::2] = ext[:, 3::2] != ext[:, 1:-2:2]
    lp = np.asarray(log_probs, dtype=float)
    top = lp.max(axis=1)
    rows = np.exp(lp - top[:, None])[:, ext]
    alpha = np.zeros(ext.shape)
    alpha[:, :2] = rows[0, :, :2]
    log = float(top.sum())
    for t in range(1, len(rows)):
        nxt = alpha.copy()
        nxt[:, 1:] += alpha[:, :-1]
        nxt[:, 2:] += alpha[:, :-2] * may_skip
        nxt *= rows[t]
        if t % 8 == 0:  # before the numbers become too small
            scale = float(nxt.max())
            if not scale > 0:
                return [-math.inf] * len(texts)
            nxt /= scale
            log += math.log(scale)
        alpha = nxt
    each = np.arange(len(texts))
    return [log + math.log(x) if x > 0 else -math.inf for x in (alpha[each, 2 * n] + alpha[each, 2 * n - 1]).tolist()]


def _most_added(log_probs: np.ndarray, unit: int) -> float:
    """The most that one more sound, somewhere on these rows, can add to the score of any text. Quick to work out:
    wherever the sound could go, "no sound" could have stood in its place."""
    total = run = 0.0
    for x in np.exp(np.minimum(log_probs[:, unit] - log_probs[:, 0], 50.0)).tolist():  # every stretch of rows it could fill
        run = min(x * (1.0 + run), 1e100)
        total += run
    return math.log(max(total, 1e-300))


def prefer(
    words: Sequence[Sequence[str]],
    others: dict[int, Sequence[Sequence[str]]],
    log_probs: np.ndarray,
    units: Units,
    *,
    cost: float = PROVEN,
) -> list[list[str]]:
    """Change the sounds of a word where the recording clearly has another way of saying it.

    words: the sounds of every word. others: word index -> other ways to say it, each a list of
    sounds (see `text.OTHER_WAYS`). Every word is judged by itself, on the audio between the nearest places
    where text and audio surely agree; a way must beat the usual one by more than `cost`."""
    out = [list(w) for w in words]
    if not others:
        return out
    lp = np.asarray(log_probs)
    ids = lambda sounds: [u for s in sounds for u in units(s)]
    tied = _Tied([ids(w) for w in words], lp)
    pairs = [p for p, q in zip(tied.pairs, tied.pairs[1:]) if q == (p[0] + 1, p[1] + 1)]  # two matches in a row
    for k, ways in others.items():
        a, b = tied.at[k], tied.at[k + 1]
        i0, i1, r0, r1 = tied.around(k, k + 1)
        if not 0 < r1 - r0 <= MOST_ROWS:  # nothing near it was recognized: keep the usual way
            continue
        usual = tied.text[a:b]
        before, after = bisect.bisect_right(pairs, (b - 2, len(lp))) - 1, bisect.bisect_left(pairs, (b, 0))
        first = max(0, tied.heard[pairs[before][1] + 1][1] - CLOSE) if before >= 0 else 0
        last = tied.heard[pairs[after][1]][2] + 1 + CLOSE if after < len(pairs) else len(lp)
        near = lp[first:last]
        tried = [(way, new) for way, new in ((way, ids(way)) for way in ways) if new[:-1] != usual or _most_added(near, new[-1]) > cost]
        if not tried:
            continue
        front, behind = tied.text[i0:a], tied.text[b:i1]
        best, *fits = _fits(lp[r0:r1], [front + new + behind for new in [usual, *(new for _, new in tried)]])
        best += cost
        for (way, _), fit in zip(tried, fits):
            if fit > best > -math.inf:
                best, out[k] = fit, list(way)
    return out


GAP = 0.6  # what a heard sound costs when it goes to an unreadable word; any other extra heard sound costs 1
TABLE = 4_000_000  # largest table filled in one go; a longer text is first cut where it and the audio clearly agree


def _gaps(text: Sequence[int | None], heard: Sequence[int]) -> list[tuple[int, int]]:
    """For every None in `text`, the stretch [start, end) of `heard` that belongs to it.

    One edit path over the whole text, in which each None takes any number of heard sounds for
    (nearly) nothing. All of them are placed at once: seen from one of them, the sounds of the others
    are not errors.
    """
    n, m = len(text), len(heard)
    h, J = np.asarray(heard, dtype=np.int64), np.arange(m + 1)
    D = np.zeros((n + 1, m + 1), np.float32)
    D[0] = J
    for i, u in enumerate(text, 1):
        if u is None:
            D[i] = np.minimum.accumulate(D[i - 1] - GAP * J) + GAP * J
        else:
            row = np.concatenate([[D[i - 1, 0] + 1], np.minimum(D[i - 1, :-1] + (h != u), D[i - 1, 1:] + 1)])
            D[i] = np.minimum.accumulate(row - J) + J
    out: list[tuple[int, int]] = []
    i, j = n, m
    while i:
        u = text[i - 1]
        if u is None:  # the shortest stretch that explains the cost
            k = int(np.flatnonzero(np.abs(D[i - 1, : j + 1] + GAP * (j - J[: j + 1]) - D[i, j]) < 1e-3)[-1])
            out.append((k, j))
            i, j = i - 1, k
        elif j and abs(D[i, j] - D[i - 1, j - 1] - (h[j - 1] != u)) < 1e-3:
            i, j = i - 1, j - 1
        elif abs(D[i, j] - D[i - 1, j] - 1) < 1e-3:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def _find_gaps(text: Sequence[int | None], heard: Sequence[int]) -> list[tuple[int, int]]:
    """`_gaps` for a text of any length: a long one is cut inside runs of sounds that match one to one."""
    if len(text) * len(heard) <= TABLE:
        return _gaps(text, heard)
    from ..long import match

    at = [k for k, u in enumerate(text) if u is not None]
    pairs = [(at[i], j) for i, j in match([text[k] for k in at], heard)]
    solid = [q for p, q, r in zip(pairs[2:], pairs[4:], pairs[6:]) if q[0] - p[0] == q[1] - p[1] == 2 and r[0] - q[0] == r[1] - q[1] == 2]
    out: list[tuple[int, int]] = []
    i0 = j0 = 0
    for i, j in solid + [(len(text), len(heard))]:
        if i < len(text) and i - i0 < 1000:
            continue
        part = text[i0:i]
        if None in part:
            if (i - i0) * (j - j0) <= 8 * TABLE:
                out += [(j0 + a, j0 + b) for a, b in _gaps(part, heard[j0:j])]
            else:  # nothing agrees here for many minutes
                out += [(j0, j0)] * sum(u is None for u in part)
        i0, j0 = i, j
    return out


def _share(sounds: list[str], weights: Sequence[float], placeholder: str) -> list[list[str]]:
    """Cut a run of sounds into one piece per token, sized by weight; every piece gets at least one sound."""
    n = len(weights)
    if len(sounds) < n:
        return [[s] for s in sounds] + [[placeholder] for _ in range(n - len(sounds))]
    total = float(sum(weights)) or float(n)
    cuts, done = [0], 0.0
    for k, w in enumerate(weights[:-1]):
        done += (w if sum(weights) else 1.0) / total
        cut = round(done * len(sounds))
        cuts.append(min(max(cut, cuts[-1] + 1), len(sounds) - (n - 1 - k)))
    cuts.append(len(sounds))
    return [sounds[a:b] for a, b in zip(cuts, cuts[1:])]


def fill_unreadable(
    words: Sequence[Sequence[str] | None],
    log_probs: np.ndarray,
    units: Units,
    symbol: Callable[[int], str | None],
    *,
    weights: Sequence[float] | None = None,
    placeholder: str = "ə",
    hushed: float | None = None,
) -> list[list[str]]:
    """Give sounds to tokens the text side could not read.

    words: sounds per word, with None where no reader handled the token (digits, symbols,
    a word in another script). Each run of None tokens is filled from what the model heard
    between the readable words on either side. A run of several tokens shares those sounds
    out by `weights` (one number per word, for example its written length; equal shares when
    not given), so every token gets a timing. The outer edges of a run are far more reliable
    than the edges between its tokens.
    symbol: column number to IPA string, or None for columns with no single sound.
    hushed: how much is taken off "no sound" where little was heard, `HUSHED` when not given.
    """
    from ..long import heard as heard_sounds

    hushed = HUSHED if hushed is None else hushed
    lp = np.asarray(log_probs)
    heard = heard_sounds(lp)  # [unit, first row, last row]
    text: list[int | None] = []
    for k, w in enumerate(words):
        if w is not None:
            text += [u for s in w for u in units(s)]
        elif k == 0 or words[k - 1] is not None:
            text.append(None)  # one mark per run
    out: list[list[str] | None] = [list(w) if w is not None else None for w in words]
    gaps = iter(_find_gaps(text, [h[0] for h in heard]) if None in text else ())
    i = 0
    while i < len(out):
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < len(out) and out[j] is None:
            j += 1
        a, b = next(gaps)
        sounds = [s for s in (symbol(h[0]) for h in heard[a:b]) if s]
        r0, r1 = heard[a - 1][2] + 1 if a else 0, heard[b][1] if b < len(heard) else len(lp)
        if len(sounds) < j - i and r1 - r0 > SPARSE:  # the model went quiet here: listen again with "no sound" made less likely
            window = np.array(lp[r0:r1])
            window[:, 0] -= hushed
            sounds = [s for s in (symbol(u) for u in heard_units(window)) if s]
        run = [float(weights[k]) for k in range(i, j)] if weights is not None else [1.0] * (j - i)
        out[i:j] = _share(sounds, run, placeholder)
        i = j
    return out  # type: ignore[return-value]
