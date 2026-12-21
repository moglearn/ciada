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
# inner layers the aligner reads: graph tensor, and the scale that brings it to a common range
LAYERS = (
    ("/encoder/0/layers.1/bypass/Add_output_0", 1.05),
    ("/encoder/1/out_combiner/Add_output_0", 0.62),
    ("/encoder/5/out_combiner/Add_output_0", 0.094),
)
WINDOW, CONTEXT = 20.0, 2.0  # a long recording is heard in windows of 20 s with 2 s of context
AT_ONCE = 4  # windows heard at the same time
_WINDOW, _FFT = 320, 512  # samples in a 20 ms mel window, and the transform it is padded to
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


def fbank(wav: np.ndarray) -> np.ndarray:
    """The speech model's input: 80 log-mel bands every 10 ms."""
    import kaldi_native_fbank as knf

    o = knf.FbankOptions()
    fo, mo = o.frame_opts, o.mel_opts
    fo.samp_freq, fo.frame_shift_ms, fo.frame_length_ms, fo.dither = SAMPLE_RATE, 10.0, 25.0, 0.0
    fo.preemph_coeff, fo.remove_dc_offset, fo.window_type = 0.97, True, "povey"
    fo.round_to_power_of_two, fo.snip_edges = True, False
    mo.num_bins, mo.low_freq, mo.high_freq = 80, 20.0, -400.0
    o.use_energy, o.use_power, o.use_log_fbank = False, True, True
    f = knf.OnlineFbank(o)
    f.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(wav, np.float32))
    f.input_finished()
    out = np.empty((f.num_frames_ready, 80), np.float32)
    for i in range(len(out)):
        out[i] = f.get_frame(i)
    if len(out) < MIN_FBANK_FRAMES:
        out = np.concatenate([out, np.full((MIN_FBANK_FRAMES - len(out), 80), SILENCE, np.float32)])
    return out


@functools.lru_cache(maxsize=1)
def _mel_tables() -> tuple[np.ndarray, np.ndarray]:
    """(triangular mel bands over the power spectrum, analysis window)"""
    scale = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    points = np.linspace(scale(60.0), scale(7600.0), MEL_BANDS + 2)
    bins = scale(np.arange(_FFT // 2) * SAMPLE_RATE / _FFT)
    weights = np.zeros((MEL_BANDS, _FFT // 2 + 1), np.float32)
    for b in range(MEL_BANDS):
        lo, mid, hi = points[b : b + 3]
        rise, fall = (bins - lo) / (mid - lo), (hi - bins) / (hi - mid)
        weights[b, : _FFT // 2] = np.where((bins > lo) & (bins < hi), np.where(bins <= mid, rise, fall), 0.0)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_WINDOW) / (_WINDOW - 1))).astype(np.float32)
    return weights, window


def mel(wav: np.ndarray) -> np.ndarray:
    """[steps, 40] mel bands on the 5 ms grid, levelled to the recording."""
    return level(raw_mel(wav))


def level(m: np.ndarray, by: np.ndarray | None = None) -> np.ndarray:
    """Mel bands (changed in place) levelled to the loudness of `by`, or of themselves."""
    by = m if by is None else by
    top = float(by.max()) - 18.0
    np.maximum(m, top, out=m)
    m -= np.percentile(np.maximum(by, top), 90, axis=0, keepdims=True).astype(np.float32)
    m /= 3.0
    m += 1.0
    return m


def raw_mel(wav: np.ndarray, block: int = 20000) -> np.ndarray:
    """[steps, 40] log mel bands on the 5 ms grid, before levelling.

    The arithmetic of Kaldi's fbank (20 ms Hann windows centred on the grid, mean removed,
    pre-emphasis 0.97, 60 to 7600 Hz), done a block of steps at a time.
    """
    weights, window = _mel_tables()
    wav = np.concatenate([np.zeros(40, np.float32), np.asarray(wav, np.float32)])
    n, hop = len(wav), int(STEP * SAMPLE_RATE)
    steps = (n + hop // 2) // hop
    m = np.empty((steps, MEL_BANDS), np.float32)
    for t0 in range(0, steps, block):
        t1 = min(steps, t0 + block)
        at = (np.arange(t0, t1) * hop - (_WINDOW - hop) // 2)[:, None] + np.arange(_WINDOW)[None]
        at = np.where(at < 0, -at - 1, at)  # mirrored at both ends
        at = np.where(at >= n, 2 * n - 1 - at, at)
        frames = wav[at]
        frames -= frames.mean(1, keepdims=True)
        frames[:, 1:] -= 0.97 * frames[:, :-1]
        frames[:, 0] -= 0.97 * frames[:, 0]
        frames *= window
        power = np.abs(np.fft.rfft(frames, _FFT, axis=1)).astype(np.float32) ** 2
        m[t0:t1] = np.log(np.maximum(power @ weights.T, np.finfo(np.float32).eps))
    return m


class Speech:
    """The loaded speech model. Call it with 16 kHz audio."""

    def __init__(self, path: str | None = None, threads: int | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        # every clip length is a new shape: the planner and the arena would each keep a block per shape
        so.enable_mem_pattern = False
        so.enable_cpu_mem_arena = False
        if threads:
            so.intra_op_num_threads, so.inter_op_num_threads = int(threads), 1
        names = [n for n, _ in LAYERS]
        with open(path or models.path("speech"), "rb") as f:
            data = f.read()
        try:
            self.session = ort.InferenceSession(add_outputs(data, names), so, providers=["CPUExecutionProvider"])
        except Exception:  # a file that already lists them
            self.session = ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])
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
