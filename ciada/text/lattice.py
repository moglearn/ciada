"""Picking one reading of a text out of many, by one pass over the recording.

A `Lattice` holds every way the text allows, as arcs between nodes; each arc is a sound (or nothing)
with a cost. `best` finds the way the speech model scores highest, costs taken off. The time it takes
grows with the number of arcs, not with the number of readings they combine to.
"""

from __future__ import annotations

from typing import Callable, Hashable, Sequence

import numpy as np

_NEG = -1e9
_NARROW = 6


class Lattice:
    """Nodes are numbered in the order they are made and every arc goes from a lower to a higher number; node 0 is the start."""

    def __init__(self) -> None:
        self.nodes = 1
        self.arcs: list[tuple[int, int, str | None, float, Hashable]] = []  # from, to, sound, cost, tag

    def node(self) -> int:
        self.nodes += 1
        return self.nodes - 1

    def arc(self, a: int, b: int, sound: str | None, cost: float = 0.0, tag: Hashable = None) -> None:
        self.arcs.append((a, b, sound, cost, tag))

    def best(
        self, log_probs: np.ndarray, units: Callable[[str], Sequence[int]], last: int, alike: dict[int, Sequence[int]] | None = None, unsaid: float = np.inf
    ) -> list[tuple[str, Hashable]] | None:
        """[(sound, tag)] of the best way from node 0 to node `last`, or None if the recording is too short for any way.

        alike: unit -> other units that count as this one, for a sound that is heard in several ways.
        unsaid: the most a unit may lose to silence in any one row, for text that is not all said."""
        # states: one for each unit of each arc, one blank for each node and one between the units of a sound
        unit: list[int] = []
        source: list[dict[int, float]] = []  # state -> the states it can follow, with what that costs
        says: list[int] = []  # the arc a state begins, or -1
        begin: set[int] = set()

        def add(u: int, arc: int = -1) -> int:
            unit.append(u), source.append({}), says.append(arc)
            return len(unit) - 1

        def link(s: int, p: int, cost: float) -> None:
            if cost < source[s].get(p, np.inf):
                source[s][p] = cost

        blank = [add(0) for _ in range(self.nodes)]
        behind: list[dict[int, float]] = [{} for _ in range(self.nodes)]  # node -> last unit states that lead to it
        opening = [np.inf] * self.nodes  # what it costs to be at a node before anything was said
        opening[0] = 0.0
        from_ = [[] for _ in range(self.nodes)]
        for k, arc in enumerate(self.arcs):
            from_[arc[0]].append(k)
        begins: dict[int, float] = {}
        for a in range(self.nodes):
            for p, c in behind[a].items():
                link(blank[a], p, c)
            if opening[a] < np.inf:
                begins[blank[a]] = opening[a]
            for k in from_[a]:
                _, b, sound, cost, _ = self.arcs[k]
                ids = units(sound) if sound else ()
                if not len(ids):
                    for p, c in behind[a].items():
                        behind[b][p] = min(behind[b].get(p, np.inf), c + cost)
                    opening[b] = min(opening[b], opening[a] + cost)
                    continue
                s = add(int(ids[0]), k)
                link(s, blank[a], cost)
                for p, c in behind[a].items():
                    if unit[p] != ids[0]:
                        link(s, p, c + cost)
                if opening[a] < np.inf:
                    begins[s] = opening[a] + cost
                for u in ids[1:]:
                    gap = add(0)
                    link(gap, s, 0.0)
                    nxt = add(int(u))
                    link(nxt, gap, 0.0)
                    if u != unit[s]:
                        link(nxt, s, 0.0)
                    s = nxt
                behind[b][s] = min(behind[b].get(s, np.inf), 0.0)
        n = len(unit)
        for s in range(n):
            source[s][s] = 0.0
        order = sorted(range(n), key=lambda s: len(source[s]))  # few states have many ways in: those are searched apart
        cut = next((k for k, s in enumerate(order) if len(source[s]) > _NARROW), n)
        groups = []
        for states in (order[:cut], order[cut:]):
            if states:
                width = max(len(source[s]) for s in states)
                P = np.zeros((width, len(states)), np.int64)
                C = np.full((width, len(states)), -_NEG, np.float32)
                for k, s in enumerate(states):
                    P[: len(source[s]), k] = list(source[s])
                    C[: len(source[s]), k] = list(source[s].values())
                groups.append((np.array(states), P, C))
        lp = np.asarray(log_probs, np.float32)
        lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
        used = sorted(set(unit))
        heard = {u: np.logaddexp.reduce(lp[:, [u, *(alike or {}).get(u, ())]], axis=1) for u in used}
        if unsaid < np.inf:
            heard = {u: np.maximum(x, lp[:, 0] - unsaid) if u else x for u, x in heard.items()}
        lp = np.stack([heard[u] for u in used], axis=1)[:, np.searchsorted(used, unit)]
        T = len(lp)
        back = np.zeros((T, n), np.int32)
        score = np.full(n, _NEG, np.float32)
        for s, c in begins.items():
            score[s] = lp[0, s] - c
        for t in range(1, T):
            new = lp[t].copy()
            for states, P, C in groups:
                x = score[P] - C
                k = x.argmax(axis=0)
                here = np.arange(len(states))
                back[t, states] = P[k, here]
                new[states] += x[k, here]
            score = new
        ends = {blank[last]: 0.0, **behind[last]}
        s = max(ends, key=lambda e: score[e] - ends[e])
        if not score[s] > _NEG / 2:
            return None
        path = [s]
        for t in range(T - 1, 0, -1):
            s = int(back[t, s])
            path.append(s)
        path.reverse()
        out = []
        for t, s in enumerate(path):
            if says[s] >= 0 and (t == 0 or path[t - 1] != s):
                out.append((self.arcs[says[s]][2], self.arcs[says[s]][4]))
        return out
