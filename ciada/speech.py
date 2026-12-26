"""The speech model: what the aligner listens with.

It turns audio into one row per 20 ms: log probabilities over 127 units (IPA symbols; column 0 is
"no sound") and the activity of three inner layers. The aligner reads both, plus 40 mel bands every
5 ms. It is the first two of the six stages of ZIPA small (https://github.com/lingjzhu/zipa, CC BY
4.0), trained further on noisy and echoing speech, and a small network taught to give what the other
four stages gave.
"""

from __future__ import annotations

import functools
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import models
from .audio import SAMPLE_RATE

FRAME = 0.02  # seconds between rows
FIRST_FRAME = 0.035  # center of row 0
STEP = 0.005  # seconds between mel rows; row g is centered on g * STEP
ROW_SAMPLES, ROW_STEPS = 320, 4  # what a row spans: samples, and steps of the mel bands
MEL_BANDS = 40
FIRST_SOUND = 4  # columns before it are no sounds: silence, and marks of which one always comes in the very first row
WINDOW, CONTEXT = 10.0, 2.0  # a recording over 14 s is heard in windows of 10 s with 2 s of context: memory grows with the window
UNITS, LAYERS = 127, 704  # columns of the speech model's two outputs
AT_ONCE = 2  # windows heard at the same time; more takes memory and is no faster
_FFT = 512  # samples a window is padded to before the transform
MIN_FBANK_FRAMES = 9
SILENCE = float(np.log(np.finfo(np.float32).eps))


@functools.lru_cache(maxsize=1)
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(min(4, os.cpu_count() or 1), "ciada")


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_pool.cache_clear)  # threads do not live on in a forked process


def side_by_side(f, items) -> list:
    """f of every item, on a few cores where this process may use them (see `THREADS`); f must not call this again."""
    if THREADS == 1 or len(items) < 2:
        return [f(x) for x in items]
    return list(_pool().map(f, items))


def with_help(f, items, at_once: int) -> list:
    """f of every item, `at_once` of them at a time, one always here: a thread that needs much memory keeps some of it on
    Linux, so there should not be one more than there is work for."""
    items = list(items)
    out: list = [None] * len(items)
    rest = iter(range(len(items)))

    def work() -> None:
        for k in rest:
            out[k] = f(items[k])

    helpers = min(at_once, len(items)) - 1
    if helpers < 1:
        work()
        return out
    with ThreadPoolExecutor(helpers) as pool:
        jobs = [pool.submit(work) for _ in range(helpers)]
        work()
        for job in jobs:
            job.result()
    return out


@functools.lru_cache(maxsize=None)
def _tables(bands: int, low: float, high: float, width: int, power: float) -> tuple[np.ndarray, np.ndarray]:
    """(triangular mel bands over the power spectrum [bins, bands], Hann analysis window raised to `power`)"""
    scale = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    points = np.linspace(scale(low), scale(high), bands + 2)
    bins = scale(np.arange(_FFT // 2) * SAMPLE_RATE / _FFT)
    weights = np.zeros((_FFT // 2 + 1, bands), np.float32)
    for b in range(bands):
        lo, mid, hi = points[b : b + 3]
        rise, fall = (bins - lo) / (mid - lo), (hi - bins) / (hi - mid)
        weights[: _FFT // 2, b] = np.where((bins > lo) & (bins < hi), np.where(bins <= mid, rise, fall), 0.0)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(width) / (width - 1))
    return weights, (window**power).astype(np.float32)


def _log_mel(wav: np.ndarray, hop: int, tables: tuple[np.ndarray, np.ndarray], lead: int = 0, block: int = 256, share=map) -> np.ndarray:
    """[steps, bands] log mel bands every `hop` samples, of the audio with `lead` zeros put before it.

    The arithmetic of Kaldi's fbank (windows centered on their step, the sound mirrored at both ends,
    mean removed, pre-emphasis 0.97, power spectrum). Done a block of steps at a time, so that the
    audio is never copied whole and the work stays in the processor's cache; `share` runs the blocks.
    """
    weights, window = tables
    width, n = len(window), lead + len(wav)
    steps = (n + hop // 2) // hop
    first = hop // 2 - width // 2  # sample at which the first window begins: before the audio
    m = np.empty((steps, weights.shape[1]), np.float32)

    def some(t: int) -> None:
        a, b = t * hop + first, (min(t + block, steps) - 1) * hop + first + width
        if a >= lead and b <= n:
            samples = wav[a - lead : b - lead]
        else:
            at = np.arange(a, b) % (2 * n)
            at = np.minimum(at, 2 * n - 1 - at) - lead
            samples = np.where(at < 0, np.float32(0), wav[np.maximum(at, 0)])
        x = np.lib.stride_tricks.sliding_window_view(samples, width)[::hop]
        x = x - x.mean(1, keepdims=True)
        y = np.float32(0.97) * x
        x[:, 1:] -= y[:, :-1]
        x[:, 0] -= y[:, 0]
        x *= window
        z = np.fft.rfft(x, _FFT, axis=1)
        power = (z.real**2 + z.imag**2).astype(np.float32)
        out = np.matmul(power, weights, out=m[t : t + block])
        np.log(np.maximum(out, np.finfo(np.float32).eps, out=out), out=out)

    list(share(some, range(0, steps, block)))
    return m


def fbank(wav: np.ndarray) -> np.ndarray:
    """The speech model's input: 80 log-mel bands, 20 to 7600 Hz, every 10 ms."""
    out = np.empty((0, 80), np.float32)
    if len(wav) >= 80:
        out = _log_mel(np.asarray(wav, np.float32), 160, _tables(80, 20.0, 7600.0, 400, 0.85), share=side_by_side)
    if len(out) < MIN_FBANK_FRAMES:
        out = np.concatenate([out, np.full((MIN_FBANK_FRAMES - len(out), 80), SILENCE, np.float32)])
    return out


def mel(wav: np.ndarray, log_probs: np.ndarray | None = None) -> np.ndarray:
    """[steps, 40] mel bands on the 5 ms grid, leveled to the speech of the recording."""
    m = raw_mel(wav)
    return level(m, on=active(m, log_probs))


def active(m: np.ndarray, log_probs: np.ndarray | None = None) -> np.ndarray:
    """[steps] False deep inside a silence: more than 0.3 s from anything loud against the quietest
    part of the recording, and from anything the speech model recognized."""
    loud = m.mean(1)
    loud = np.convolve(np.pad(loud, 2, mode="edge"), np.full(5, 0.2, np.float32), "valid")
    low, high = np.percentile(loud, (5, 99))
    on = loud > min(low + 1.5, (low + high) / 2)
    if log_probs is not None:
        heard = np.flatnonzero(1 - np.exp(log_probs[:, 0]) > 0.2)
        steps = (heard[:, None] * ROW_STEPS + 5 + np.arange(ROW_STEPS)).ravel()  # row r is centered on step 4 r + 7: the steps around it
        on[steps[steps < len(on)]] = True
    total = np.concatenate([[0], np.cumsum(on)])
    t = np.arange(len(on))
    return total[np.minimum(t + 61, len(on))] > total[np.maximum(t - 60, 0)]


def level(m: np.ndarray, by: np.ndarray | None = None, on: np.ndarray | None = None) -> np.ndarray:
    """Mel bands (changed in place) leveled to the loudness of `by`, or of themselves.

    With `on`, the steps with speech, silence does not count, and a passage much louder or quieter
    than the rest (a second speaker far from the microphone) is brought closer to it."""
    by = m if by is None else by
    top = float(by.max()) - 18.0
    np.maximum(m, top, out=m)
    everything = on is None or on.all() or not on.any()
    few = 10 if len(m) < 50_000 else 1  # bands at a time, so that an hour is not copied whole

    def some(k: int) -> None:
        speech = np.maximum(by[:, k : k + few], top) if everything else m[on, k : k + few]
        m[:, k : k + few] -= np.percentile(speech, 90, axis=0, overwrite_input=True).astype(np.float32)

    side_by_side(some, range(0, m.shape[1], few))
    if on is not None and np.count_nonzero(on) > 2 * NEAR:
        m -= _apart(m, on)[:, None]
    m /= 3.0
    m += 1.0
    return m


NEAR = 800  # steps: 4 s


def _apart(m: np.ndarray, on: np.ndarray, every: int = 400, ignored: float = 1.0) -> np.ndarray:
    """[steps] how much louder the speech within 4 s of each step is than the rest, less the first
    `ignored`: ordinary ups and downs stay as they are."""
    where = np.flatnonzero(on)
    at = np.arange(0, len(m) + every, every)

    def one(t: int) -> float:
        a, b = np.searchsorted(where, (t - NEAR, t + NEAR))
        if b - a < NEAR:  # little speech nearby: the nearest 4 s of it
            a = max(0, min(int(np.searchsorted(where, t)) - NEAR // 2, len(where) - NEAR))
            b = a + NEAR
        x = float(np.percentile(m[where[a:b]], 90, axis=0, overwrite_input=True).mean())
        return float(np.sign(x) * max(0.0, abs(x) - ignored))

    out = side_by_side(one, at)
    return np.interp(np.arange(len(m)), at, out).astype(np.float32)


def raw_mel(wav: np.ndarray) -> np.ndarray:
    """[steps, 40] log mel bands, 60 to 7600 Hz, on the 5 ms grid, before leveling."""
    return _log_mel(np.asarray(wav, np.float32), int(STEP * SAMPLE_RATE), _tables(MEL_BANDS, 60.0, 7600.0, 320, 1.0), lead=40)


class Speech:
    """The loaded speech model. Call it with 16 kHz audio."""

    def __init__(self, path: str | None = None, threads: int | None = None):
        self.session = models.session(path or models.path("speech"), threads)

    def _run(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = fbank(wav)
        log_probs, layers = self.session.run(["log_probs", "layers"], {"x": x[None], "x_lens": np.array([len(x)], np.int64)})
        return log_probs[0].astype(np.float16), layers[0]

    def __call__(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> (log probabilities [rows, 127] float16, inner layers [rows, 704] int8 in steps of 1/32)"""
        n, win, ctx = len(wav), int(WINDOW * SAMPLE_RATE), int(CONTEXT * SAMPLE_RATE)
        if n <= win + 2 * ctx:
            return self._run(wav)
        windows, s = [], 0
        while True:
            last = s + win >= n or n - (s + win) < ctx
            windows.append((s, last))
            if last:
                break
            s += win

        def hear(window):
            s, last = window
            a = max(0, s - ctx)
            lp, enc = self._run(wav[a : n if last else s + win + ctx])
            k, r = (s - a) // ROW_SAMPLES, s // ROW_SAMPLES  # where the window itself begins: in these rows, and in all of them
            count = len(lp) - k if last else win // ROW_SAMPLES
            log_probs[r : r + count], layers[r : r + count] = lp[k : k + count], enc[k : k + count]
            return r + count

        # written straight into place, so that an hour is never held twice
        log_probs, layers = np.empty((n // ROW_SAMPLES + 1, UNITS), np.float16), np.empty((n // ROW_SAMPLES + 1, LAYERS), np.int8)
        # a few windows at a time: the same numbers as one after another, in about two thirds of the time
        rows = max(with_help(hear, windows, AT_ONCE))
        return log_probs[:rows], layers[:rows]


_SPEECH: Speech | None = None
_LOCK = threading.Lock()
THREADS: int | None = None  # threads of the shared session; None lets the runtime decide. Set before first use.


def default() -> Speech:
    global _SPEECH
    with _LOCK:
        if _SPEECH is None:
            _SPEECH = Speech(threads=THREADS)
    return _SPEECH
