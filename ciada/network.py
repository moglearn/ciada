"""The aligner's networks.

Six small networks, averaged, in two graphs. `listen` reads the audio once: mel bands, the
speech model's inner layers and its probabilities, all on a 5 ms grid. `pairs` then scores, for
every 5 ms step, how well that step fits as the change from one sound of the text into the next,
into a pause, or out of one. A second text for the same audio (a word left out, a passage moved)
only needs `pairs` again, which is cheap.
"""

from __future__ import annotations

import threading
from typing import NamedTuple, Sequence

import numpy as np

from . import models
from .sounds import describe
from .speech import FIRST_FRAME, FRAME, STEP


class Heard(NamedTuple):
    """What `listen` keeps of a stretch of audio."""

    layers: tuple[np.ndarray, ...]  # one [d, steps] array per network
    pause: np.ndarray  # [steps] score of staying in a pause
    steps: int


class Scores(NamedTuple):
    """Scores on the 5 ms grid for K sounds."""

    change: np.ndarray  # [K, steps] sound k-1 changes straight into sound k
    to_pause: np.ndarray  # [K + 1, steps] sound k-1 ends and a pause starts
    from_pause: np.ndarray  # [K, steps] a pause ends and sound k starts
    pause: np.ndarray  # [steps]


class Network:
    def __init__(self, listen: str | None = None, pairs: str | None = None, threads: int | None = None):
        import onnxruntime as ort

        def session(path: str):
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.enable_mem_pattern = False
            so.enable_cpu_mem_arena = False  # every call has its own shape; the arena would keep a block for each
            if threads:
                so.intra_op_num_threads, so.inter_op_num_threads = int(threads), 1
            return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])

        self._listen = session(listen or models.path("listen"))
        self._pairs = session(pairs or models.path("pairs"))
        self._layer_names = [i.name for i in self._pairs.get_inputs() if i.name not in ("ph", "ws")]

    def listen(self, mel: np.ndarray, layers: np.ndarray, log_probs: np.ndarray) -> Heard:
        """mel [steps, 40] on 5 ms; layers and log_probs as `speech.Speech` returns them, on its 20 ms rows."""
        g = np.clip((np.arange(len(mel)) * STEP - FIRST_FRAME) / FRAME, 0, len(log_probs) - 1)
        i = np.floor(g).astype(np.int64)
        out = self._listen.run(None, {
            "mel": np.ascontiguousarray(mel, np.float32),
            "enc": np.asarray(layers, np.float32) / 32,
            "lp": np.maximum(np.asarray(log_probs, np.float32), -60.0),
            "i": i, "j": np.minimum(i + 1, len(log_probs) - 1), "w": (g - i).astype(np.float32),
        })  # fmt: skip
        return Heard(tuple(out[:-1]), out[-1], len(mel))

    def pairs(self, heard: Heard, sounds: Sequence[str], word: Sequence[int]) -> Scores:
        """sounds: IPA strings in order; word[k]: which word sound k belongs to."""
        pause = describe(None)
        feed = dict(zip(self._layer_names, heard.layers))
        feed["ph"] = np.stack([pause] + [describe(s) for s in sounds] + [pause])
        feed["ws"] = np.array([k == 0 or word[k] != word[k - 1] for k in range(len(word))], np.float32)
        pp, ps, sp = self._pairs.run(None, feed)
        return Scores(pp, ps, sp, heard.pause)


_NETWORK: Network | None = None
_LOCK = threading.Lock()
THREADS: int | None = None  # threads of the shared session; None lets the runtime decide. Set before first use.


def default() -> Network:
    global _NETWORK
    with _LOCK:
        if _NETWORK is None:
            _NETWORK = Network(threads=THREADS)
    return _NETWORK
