"""Two checks on an alignment: how far off an edge may be, and whether a word was said at all.

Give-or-take ranges. The search knows how spread out the weight of each edge is. A table, fitted
on recordings with hand-placed edges, turns that spread into distances: the typical error, and
the distances that held 80 % and 90 % of the real edges.

Words never said. A word in the text that is not in the audio still gets squeezed in somewhere.
Six signs give it away (how little time it got per sound, how badly its sounds fit the stretch it
was given, how unsure its edges are, how much better the whole text fits with the word than
without it, in total and per sound, and its length); a small logistic model weighs them. The most
suspicious word is taken out, the rest is aligned again, and so on, at most three times.
"""

from __future__ import annotations

import functools
import json
from importlib import resources
from typing import Sequence

import numpy as np

from . import search
from .network import Heard, Network
from .sounds import units
from .speech import FIRST_FRAME, FRAME
from .text.choose import ctc_log_prob

ROUNDS = 3


@functools.lru_cache(maxsize=None)
def _tables() -> dict:
    return json.loads(resources.files("ciada").joinpath("data/checks.json").read_text())


def ranges(spread: float) -> tuple[float, float, float]:
    """Spread of an edge's weight (seconds) -> (typical error, 80 % range, 90 % range), in seconds."""
    t = _tables()["ranges"]
    k = int(np.searchsorted(t["upper"], spread))
    return t["typical"][k], t["r80"][k], t["r90"][k]


def _flatten(word_sounds: Sequence[Sequence[str]]) -> tuple[list[str], list[int]]:
    return [s for w in word_sounds for s in w], [i for i, w in enumerate(word_sounds) for _ in w]


def _signs(net: Network, heard: Heard, log_probs: np.ndarray, word_sounds: Sequence[Sequence[str]]):
    sounds, word = _flatten(word_sounds)
    path = search.decode(net.pairs(heard, sounds, word), word)
    if path is None:
        return None, None
    lp = np.asarray(log_probs, np.float64)
    lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
    best = lp.max(axis=1)
    rows, k = [], 0
    for i, w in enumerate(word_sounds):
        a, b = path.start[k], path.end[k + len(w) - 1]
        i0 = max(0, int((a - FIRST_FRAME) / FRAME))
        i1 = max(min(len(lp), int(np.ceil((b - FIRST_FRAME) / FRAME)) + 1), i0 + 1)
        ids = [u for s in w for u in units(s)]
        fit = (ctc_log_prob(lp[i0:i1], ids) - best[i0:i1].sum()) / max(len(ids), 1) if i1 - i0 >= len(ids) else -30.0
        gain = 0.0
        if len(word_sounds) > 1:
            rest = list(word_sounds[:i]) + list(word_sounds[i + 1 :])
            s2, w2 = _flatten(rest)
            gain = path.total - search.total(net.pairs(heard, s2, w2), w2)
        rows.append([np.log(max(b - a, 1e-3) / len(w)), fit, min(path.sure[k], path.sure[k + len(w) - 1]), gain, gain / len(w), float(len(w))])
        k += len(w)
    return np.clip(np.nan_to_num(np.array(rows), nan=0.0, neginf=-60.0, posinf=60.0), -60.0, 60.0), path


def unsaid(net: Network, heard: Heard, log_probs: np.ndarray, word_sounds: Sequence[Sequence[str]]):
    """-> (said: one bool per word, path over the sounds of the words that were said), or (None, None) if the audio is too short."""
    t = _tables()["unsaid"]
    mean, scale, weight = (np.array(t[k]) for k in ("mean", "scale", "weight"))
    keep = list(range(len(word_sounds)))
    signs, path = _signs(net, heard, log_probs, word_sounds)
    if path is None:
        return None, None
    for _ in range(ROUNDS):
        if len(keep) < 3:
            break
        p = 1.0 / (1.0 + np.exp(-(((signs - mean) / scale) @ weight + t["bias"])))
        worst = int(p.argmax())
        if p[worst] <= t["line"]:
            break
        trial = keep[:worst] + keep[worst + 1 :]
        s2, p2 = _signs(net, heard, log_probs, [word_sounds[i] for i in trial])
        if p2 is None:
            break
        keep, signs, path = trial, s2, p2
    said = np.zeros(len(word_sounds), bool)
    said[keep] = True
    return said, path
