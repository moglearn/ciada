"""Two checks on an alignment: how far off an edge may be, and whether a word was said at all.

Give-or-take ranges. The search knows how spread out the weight of each edge is. A table, fitted
on recordings with edges placed or corrected by people, turns that spread into distances: the typical error, and
the distances that held 80 % and 90 % of the real edges there. On new recordings the last one holds
about three edges in four.

Words never said. A word in the text that is not in the audio still gets squeezed in somewhere, but
the text fits the audio little better with it than without it: a sound that was said is worth 9 or so
(logarithm of how much better the whole text fits), one that was not is worth 2. Words, and runs of
words, worth less than WORTH a sound are taken out, the least worthy first.
"""

from __future__ import annotations

import functools
import json
from importlib import resources
from typing import Callable, Sequence

import numpy as np

from . import search
from .network import Scores
from .speech import FIRST_SOUND

WORTH = 4.0  # what each sound of a word must add to how well the text fits, or the word was not said
DOUBT = 1.25  # runs of words are looked at once some word is worth less than this many times WORTH a sound
LONGEST_RUN = 6  # words taken out in one go


@functools.lru_cache(maxsize=None)
def _tables() -> dict:
    return json.loads(resources.files("ciada").joinpath("data/checks.json").read_text())


def ranges(spread: float) -> tuple[float, float, float]:
    """Spread of an edge's weight (seconds) -> (typical error, 80 % range, 90 % range), in seconds."""
    t = _tables()["ranges"]
    k = int(np.searchsorted(t["upper"], spread))
    return t["typical"][k], t["r80"][k], t["r90"][k]


def fit(total: float, sounds: int, log_probs: np.ndarray) -> float:
    """How well a text and a recording belong together: what the search scored per sound outside the pauses, less
    what the clarity of the recording alone would give (how sure the speech model is of the sounds it hears).

    On practice clips a right text gets 5.7 in the middle, 5 in noise; another text of the same language
    gets 0, or 1 in noise. A few words fit almost any speech somewhere: four wrong ones get 4."""
    p = np.asarray(log_probs, np.float32)
    best = p.argmax(axis=1)
    top = np.exp(p[np.arange(len(p)), best][best >= FIRST_SOUND])
    return total / max(sounds, 1) - 10.0 * float(top.mean() if len(top) else 1.0)


def unsaid(score: Callable[..., Scores], word_sounds: Sequence[Sequence[str]]) -> tuple[np.ndarray, search.Path] | tuple[None, None]:
    """-> (said: one bool per word, path over the sounds of the words that were said), or (None, None) if the audio is too short.

    score(sounds, word): the networks' scores of a text on this audio."""
    needed = [WORTH * len(w) for w in word_sounds]
    keep = list(range(len(word_sounds)))
    path = None
    while True:
        sounds, word = search.flat([word_sounds[i] for i in keep])
        found = search.decode_without(score, sounds, word)
        if found is None:
            return None, None
        path, lost = found
        # runs of words are only tried where a single word looks doubtful: they take longer
        if not any(x < DOUBT * needed[keep[i]] for (i, _), x in lost.items()):
            break
        _, lost = search.decode_without(score, sounds, word, LONGEST_RUN)
        short = {(i, j): x - sum(needed[k] for k in keep[i:j]) for (i, j), x in lost.items()}
        i, j = min(short, key=short.get)
        if short[i, j] >= 0:
            break
        keep = keep[:i] + keep[j:]
    # a word taken out along with its neighbors may have been said after all
    while len(keep) < len(word_sounds):
        best = None
        for k in sorted(set(range(len(word_sounds))) - set(keep)):
            trial = sorted(keep + [k])
            sounds, word = search.flat([word_sounds[i] for i in trial])
            p = search.decode(score(sounds, word), word)
            if p is not None and p.total - path.total > needed[k] and (best is None or p.total - needed[k] > best[0]):
                best = p.total - needed[k], trial, p
        if best is None:
            break
        _, keep, path = best
    said = np.zeros(len(word_sounds), bool)
    said[keep] = True
    return said, path
