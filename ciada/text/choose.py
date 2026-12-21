"""Letting the recording decide what the text leaves open.

Everything here works on `log_probs`: the speech model's output, one row per 20 ms frame and one
column per unit, column 0 being "no sound" (blank). `units` is a function from a sound (an IPA
string) to the list of column numbers that spell it; the caller supplies it, so this module
knows nothing about any particular model.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .arabic import is_vowel

Units = Callable[[str], Sequence[int]]

_NEG = -1e30
FRAME = 0.02  # seconds between frames
FIRST_FRAME = 0.035  # centre of frame 0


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


def _edit_row(ref: Sequence[int], hyp: Sequence[int]) -> np.ndarray:
    """Edit distance of `ref` against every prefix of `hyp`."""
    d = np.arange(len(hyp) + 1, dtype=float)
    for x in ref:
        n = np.empty_like(d)
        n[0] = d[0] + 1
        for j in range(1, len(hyp) + 1):
            n[j] = min(d[j] + 1, n[j - 1] + 1, d[j - 1] + (x != hyp[j - 1]))
        d = n
    return d


def _between(left: Sequence[int], right: Sequence[int], heard: Sequence[int]) -> tuple[int, int]:
    """Where in `heard` the part explained by neither `left` nor `right` sits."""
    dl = _edit_row(left, heard)
    dr = _edit_row(list(right)[::-1], list(heard)[::-1])[::-1]
    split = [0]  # latest best end of the left part, for every position
    for i in range(1, len(dl)):
        split.append(i if dl[i] <= dl[split[-1]] else split[-1])
    best = (float("inf"), 0, 0)
    for j in range(len(heard) + 1):
        c = dl[split[j]] + dr[j]
        if c < best[0]:
            best = (c, split[j], j)
    return best[1], best[2]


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
) -> list[list[str]]:
    """Give sounds to tokens the text side could not read.

    words: sounds per word, with None where no reader handled the token (digits, symbols,
    a word in another script). Each run of None tokens is filled from what the model heard
    between the readable words on either side. A run of several tokens shares those sounds
    out by `weights` (one number per word, for example its written length; equal shares when
    not given), so every token gets a timing. The outer edges of a run are far more reliable
    than the edges between its tokens.
    symbol: column number to IPA string, or None for columns with no single sound.
    """
    heard = heard_units(log_probs)
    ids = lambda sounds: [u for s in sounds for u in units(s)]
    out: list[list[str] | None] = [list(w) if w is not None else None for w in words]
    i = 0
    while i < len(out):
        if out[i] is not None:
            i += 1
            continue
        j = i
        while j < len(out) and out[j] is None:
            j += 1
        left = ids([s for w in out[:i] for s in (w or [])])
        right = ids([s for w in words[j:] if w is not None for s in w])
        a, b = _between(left, right, heard)
        sounds = [s for s in (symbol(u) for u in heard[a:b]) if s]
        run = [float(weights[k]) for k in range(i, j)] if weights is not None else [1.0] * (j - i)
        out[i:j] = _share(sounds, run, placeholder)
        i = j
    return out  # type: ignore[return-value]
