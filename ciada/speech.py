"""The speech model: what the aligner listens with.

ZIPA small (https://github.com/lingjzhu/zipa, CC BY 4.0) turns audio into one row per 20 ms:
log probabilities over 127 units (IPA symbols; column 0 is "no sound") and the activity of three
of its inner layers. The aligner reads both, plus 40 mel bands every 5 ms.
"""

from __future__ import annotations

import functools
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import models
from .audio import SAMPLE_RATE

FRAME = 0.02  # seconds between rows
FIRST_FRAME = 0.035  # centre of row 0
STEP = 0.005  # seconds between mel rows; row g is centred on g * STEP
MEL_BANDS = 40
FIRST_SOUND = 4  # columns before it are no sounds: silence, and marks of which one always comes in the very first row
# inner layers the aligner reads: graph tensor, and the scale that brings it to a common range
LAYERS = (
    ("/encoder/0/layers.1/bypass/Add_output_0", 1.05),
    ("/encoder/1/out_combiner/Add_output_0", 0.62),
    ("/encoder/5/out_combiner/Add_output_0", 0.094),
)
WINDOW, CONTEXT = 10.0, 2.0  # a recording over 14 s is heard in windows of 10 s with 2 s of context: memory grows with the window
AT_ONCE = 2  # windows heard at the same time; more takes memory and is no faster
_FFT = 512  # samples a window is padded to before the transform
MIN_FBANK_FRAMES = 9
SILENCE = float(np.log(np.finfo(np.float32).eps))


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | 0x80 if n else b)
        if not n:
            return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    return _varint((number << 3) | 2) + _varint(len(payload)) + payload


def _read_varint(buf, i: int) -> tuple[int, int]:
    shift = n = 0
    while True:
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, i
        shift += 7


def add_outputs(model: bytes, names) -> bytes:
    """An ONNX model with the named inner tensors added to its outputs.

    A repeated protobuf field can be extended by appending to its message, so this needs no
    `onnx` package: ModelProto.graph is field 7, GraphProto.output is field 12.
    """

    def value_info(name: str) -> bytes:
        shape = b"".join(_field(1, _field(2, f"{name}_d{k}".encode())) for k in range(3))
        tensor = _varint(1 << 3) + _varint(1) + _field(2, shape)  # float, three free dimensions
        return _field(1, name.encode()) + _field(2, _field(1, tensor))

    buf = memoryview(model)
    i = 0
    while i < len(buf):
        start = i
        key, i = _read_varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            _, i = _read_varint(buf, i)
        elif wire == 1:
            i += 8
        elif wire == 5:
            i += 4
        elif wire == 2:
            n, j = _read_varint(buf, i)
            if number == 7:
                graph = bytes(buf[j : j + n]) + b"".join(_field(12, value_info(x)) for x in names)
                return bytes(buf[:start]) + _field(7, graph) + bytes(buf[j + n :])
            i = j + n
        else:
            raise ValueError(f"unexpected protobuf wire type {wire}")
    raise ValueError("no graph in the ONNX model")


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


def _log_mel(wav: np.ndarray, hop: int, tables: tuple[np.ndarray, np.ndarray], block: int = 1000) -> np.ndarray:
    """[steps, bands] log mel bands every `hop` samples.

    The arithmetic of Kaldi's fbank (windows centred on their step, the sound mirrored at both ends,
    mean removed, pre-emphasis 0.97, power spectrum), done a block of steps at a time.
    """
    weights, window = tables
    width, n = len(window), len(wav)
    steps = (n + hop // 2) // hop
    before = width // 2 - hop // 2
    wav = np.pad(wav, (before, max(0, (steps - 1) * hop + width - before - n)), "symmetric")
    frames = np.lib.stride_tricks.sliding_window_view(wav, width)[::hop][:steps]
    m = np.empty((steps, weights.shape[1]), np.float32)
    for t in range(0, steps, block):
        x = frames[t : t + block]
        x = x - x.mean(1, keepdims=True)
        y = np.empty_like(x)
        y[:, 1:] = x[:, 1:] - np.float32(0.97) * x[:, :-1]
        y[:, 0] = x[:, 0] - np.float32(0.97) * x[:, 0]
        y *= window
        z = np.fft.rfft(y, _FFT, axis=1)
        power = (z.real**2 + z.imag**2).astype(np.float32)
        m[t : t + block] = np.log(np.maximum(power @ weights, np.finfo(np.float32).eps))
    return m


def fbank(wav: np.ndarray) -> np.ndarray:
    """The speech model's input: 80 log-mel bands, 20 to 7600 Hz, every 10 ms."""
    out = np.empty((0, 80), np.float32)
    if len(wav) >= 80:
        out = _log_mel(np.asarray(wav, np.float32), 160, _tables(80, 20.0, 7600.0, 400, 0.85))
    if len(out) < MIN_FBANK_FRAMES:
        out = np.concatenate([out, np.full((MIN_FBANK_FRAMES - len(out), 80), SILENCE, np.float32)])
    return out


def mel(wav: np.ndarray, log_probs: np.ndarray | None = None) -> np.ndarray:
    """[steps, 40] mel bands on the 5 ms grid, levelled to the speech of the recording."""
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
        steps = (heard[:, None] * 4 + 5 + np.arange(4)).ravel()
        on[steps[steps < len(on)]] = True
    total = np.concatenate([[0], np.cumsum(on)])
    t = np.arange(len(on))
    return total[np.minimum(t + 61, len(on))] > total[np.maximum(t - 60, 0)]


def level(m: np.ndarray, by: np.ndarray | None = None, on: np.ndarray | None = None) -> np.ndarray:
    """Mel bands (changed in place) levelled to the loudness of `by`, or of themselves.

    With `on`, the steps with speech, silence does not count, and a passage much louder or quieter
    than the rest (a second speaker far from the microphone) is brought closer to it."""
    by = m if by is None else by
    top = float(by.max()) - 18.0
    np.maximum(m, top, out=m)
    speech = np.maximum(by, top) if on is None or on.all() or not on.any() else m[on]
    usual = np.percentile(speech, 90, axis=0, keepdims=True).astype(np.float32)
    m -= usual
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
    out = np.zeros(len(at))
    for i, t in enumerate(at):
        a, b = np.searchsorted(where, (t - NEAR, t + NEAR))
        if b - a < NEAR:  # little speech nearby: the nearest 4 s of it
            a = max(0, min(int(np.searchsorted(where, t)) - NEAR // 2, len(where) - NEAR))
            b = a + NEAR
        x = float(np.percentile(m[where[a:b]], 90, axis=0).mean())
        out[i] = np.sign(x) * max(0.0, abs(x) - ignored)
    return np.interp(np.arange(len(m)), at, out).astype(np.float32)


def raw_mel(wav: np.ndarray) -> np.ndarray:
    """[steps, 40] log mel bands, 60 to 7600 Hz, on the 5 ms grid, before levelling."""
    wav = np.concatenate([np.zeros(40, np.float32), np.asarray(wav, np.float32)])
    return _log_mel(wav, int(STEP * SAMPLE_RATE), _tables(MEL_BANDS, 60.0, 7600.0, 320, 1.0))


class Speech:
    """The loaded speech model. Call it with 16 kHz audio."""

    def __init__(self, path: str | None = None, threads: int | None = None):
        names = [n for n, _ in LAYERS]
        with open(path or models.path("speech"), "rb") as f:
            data = f.read()
        try:
            self.session = models.session(add_outputs(data, names), threads)
        except Exception:  # a file that already lists them
            self.session = models.session(data, threads)
        have = {o.name for o in self.session.get_outputs()}
        if not set(names) <= have:
            raise models.ModelError("the speech model file does not give the inner layers the aligner reads")
        self._outputs = ["log_probs", "log_probs_len"] + names

    def _run(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = fbank(wav)
        res = self.session.run(self._outputs, {"x": x[None], "x_lens": np.array([len(x)], np.int64)})
        n = int(res[1][0])
        layers = []
        for v, (_, scale) in zip(res[2:], LAYERS):
            v = v[:, 0] if v.shape[1] == 1 and v.shape[0] != 1 else v[0]
            layers.append(v[:n] / scale)
        # kept the way the aligner was trained on them, which is also compact: layers as whole steps of 1/32, probabilities in half precision
        return res[0][0, :n].astype(np.float16), np.clip(np.round(np.concatenate(layers, 1) * 32), -127, 127).astype(np.int8)

    def __call__(self, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """-> (log probabilities [rows, 127] float16, inner layers [rows, 704] int8 in steps of 1/32)"""
        n, win, ctx = len(wav), int(WINDOW * SAMPLE_RATE), int(CONTEXT * SAMPLE_RATE)
        if n <= win + 2 * ctx:
            return self._run(wav)
        rows = int(WINDOW / FRAME)
        windows, s = [], 0
        while True:
            a = max(0, s - ctx)
            last = s + win >= n or n - (s + win) < ctx
            windows.append((a, n if last else s + win + ctx, (s - a) // 320, last))
            if last:
                break
            s += win

        def hear(window):
            a, b, k, last = window
            lp, enc = self._run(wav[a:b])
            return (lp[k:], enc[k:]) if last else (lp[k : k + rows], enc[k : k + rows])

        # a few windows at a time: the same numbers as one after another, in about two thirds of the time
        with ThreadPoolExecutor(min(AT_ONCE, len(windows))) as pool:
            parts = list(pool.map(hear, windows))
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


_SPEECH: Speech | None = None
_LOCK = threading.Lock()
THREADS: int | None = None  # threads of the shared session; None lets the runtime decide. Set before first use.


def default() -> Speech:
    global _SPEECH
    with _LOCK:
        if _SPEECH is None:
            _SPEECH = Speech(threads=THREADS)
    return _SPEECH
