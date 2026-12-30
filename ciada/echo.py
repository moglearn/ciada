"""Taking the room out of a recording made at a distance.

In a room the end of every sound rings on, so its edges are heard late. Weighted prediction error
(Nakatani and others, 2010) predicts what is still ringing in each frequency from what was heard
there 16 to 90 ms earlier, and takes it away. It needs no training and one microphone. Recordings
without echo are left exactly as they are.
"""

from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE
from .speech import side_by_side

_FFT, _HOP = 512, 128  # samples: 32 ms windows every 8 ms
_TAPS, _DELAY = 10, 2  # steps of the past used for the prediction, and how many of the latest are left out
_BLOCK = 2500  # steps (20 s) that share one prediction
_FEW, _BINS = 256, 8  # windows transformed, and bins cleaned, in one go: work space that fits the processor's cache, however long the recording
_WINDOW = np.hanning(_FFT + 1)[:_FFT].astype(np.float32)
_BANDS = ((8, 16), (16, 28), (28, 44), (44, 64), (64, 96), (96, 140), (140, 224))  # bins of 31 Hz
FALL = -160.0  # dB per second; without echo the bands fall faster than this
TAKEN = 0.15  # share of the energy the prediction must explain


def _steps(n: int) -> int:
    """How many windows a recording of n samples is cut into."""
    return (_FFT + _HOP - n % _HOP + n) // _HOP + 1


def _spectrum(wav: np.ndarray, start: int = 0, stop: int | None = None) -> np.ndarray:
    """The windows from start to stop as [steps, bins]; the first begins a window's length before the audio."""
    stop = _steps(len(wav)) if stop is None else stop
    a, b = (start - _FFT // _HOP) * _HOP, (stop - 1) * _HOP
    x = wav[max(a, 0) : max(b, 0)]
    if len(x) < b - a:
        x = np.pad(x, (max(-a, 0), b - max(a, len(wav)) if b > len(wav) else 0))
    windows = np.lib.stride_tricks.sliding_window_view(x, _FFT)[::_HOP]
    out = np.empty((stop - start, _FFT // 2 + 1), np.complex64)
    for k in range(0, len(out), _FEW):
        out[k : k + _FEW] = np.fft.rfft(windows[k : k + _FEW] * _WINDOW, axis=1)
    return out


def _add(out: np.ndarray, spectrum: np.ndarray, start: int) -> None:
    """Add the windows from step start on to `out`, which begins where the first window of all does."""
    frames = np.empty((len(spectrum), _FFT), np.float32)
    for k in range(0, len(frames), _FEW):
        frames[k : k + _FEW] = np.fft.irfft(spectrum[k : k + _FEW], _FFT, axis=1)
        frames[k : k + _FEW] *= _WINDOW
    for k in range(_FFT // _HOP):
        part = frames[k :: _FFT // _HOP].reshape(-1)
        out[(start + k) * _HOP : (start + k) * _HOP + len(part)] += part


def _levels(wav: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """[steps, bands] loudness of each band in dB. keep: takes the whole spectrum, for a recording short enough to hold it."""
    n = _steps(len(wav))

    def some(k: int) -> np.ndarray:
        spectrum = _spectrum(wav, k, min(k + _FEW, n))
        if keep is not None:
            keep[k : k + _FEW] = spectrum
        power = spectrum.real**2 + spectrum.imag**2
        return np.stack([power[:, a:b].sum(1) for a, b in _BANDS], 1)

    return 10 * np.log10(np.concatenate(side_by_side(some, range(0, n, _FEW))) + 1e-9)


def fall(levels: np.ndarray) -> float:
    """How fast the bands die away, in dB per second: the middle one of all 64 ms stretches of steady fall."""
    down = np.zeros((len(levels), levels.shape[1]), np.int32)  # how many steps so far went down, in each band
    np.cumsum(levels[1:] < levels[:-1], axis=0, out=down[1:])
    falling = down[8:] - down[:-8] >= 7
    loud = levels[:-8] > np.percentile(levels, 95, axis=0) - 25
    slopes = (levels[8:] - levels[:-8])[falling & loud] / (8 * _HOP / SAMPLE_RATE)
    return float(np.median(slopes)) if len(slopes) > 10 else -np.inf


def _without_ringing(y: np.ndarray, start: int, stop: int) -> np.ndarray:
    """[steps, bins] steps start to stop of the spectrum y, less what is still ringing in them from the steps before."""
    out = np.empty((stop - start, y.shape[1]), np.complex64)
    ridge = np.eye(_TAPS, dtype=np.complex64)
    before = _DELAY + _TAPS - 1
    past = np.empty((_BINS, stop - start, _TAPS + 1), np.complex64)  # [bins, steps, taps, then the step itself]
    for f in range(0, y.shape[1], _BINS):  # every bin is predicted from itself alone
        bins = np.zeros((min(_BINS, y.shape[1] - f), before + stop), np.complex64)  # nothing was heard before the first step
        bins[:, before:] = y[:stop, f : f + _BINS].T
        x = past[: len(bins)]
        x[:, :, :_TAPS] = np.lib.stride_tricks.sliding_window_view(bins, _TAPS, axis=1)[:, start : start + len(out), ::-1]
        x[:, :, _TAPS] = clean = now = bins[:, before + start :]
        parts = x.view(np.float32)[:, :, : 2 * _TAPS]  # real and imaginary: numpy is slow with a complex number and a real one
        for _ in range(2):
            power = clean.real**2 + clean.imag**2
            power[:, 1:-1] = (power[:, :-2] + power[:, 1:-1] + power[:, 2:]) / 3
            power = np.maximum(power, power.max(1, keepdims=True) * 1e-6 + 1e-12)
            weighed = (parts * (np.float32(1) / power)[:, :, None]).view(np.complex64)
            both = np.matmul(np.conj(weighed, out=weighed).transpose(0, 2, 1), x)
            size = np.trace(both[:, :, :_TAPS], axis1=1, axis2=2).real[:, None, None] / _TAPS
            filters = np.linalg.solve(both[:, :, :_TAPS] + (size * 1e-3 + 1e-8) * ridge, both[:, :, _TAPS:])
            clean = now - np.matmul(x[:, :, :_TAPS], filters)[:, :, 0]
        out[:, f : f + _BINS] = clean.T
    return out


def reduce_echo(wav: np.ndarray) -> np.ndarray:
    """The recording with its late echo taken away, or the same array when it has none.

    Works through the recording in stretches of about 20 s, so that beyond the result an hour needs hardly more memory than a minute."""
    n = _steps(len(wav))
    if n < 100:
        return wav
    cuts = [round(q) for q in np.linspace(0, n, max(1, round(n / _BLOCK)) + 1)]
    pieces = list(zip(cuts, cuts[1:]))
    whole = np.empty((n, _FFT // 2 + 1), np.complex64) if len(pieces) == 1 else None
    if fall(_levels(wav, whole)) < FALL:
        return wav
    out = np.zeros((n + _FFT // _HOP) * _HOP, np.float32)
    before = after = 0.0
    for a, b in pieces:
        first = max(0, a - _DELAY - _TAPS)
        y = _spectrum(wav, first, b) if whole is None else whole
        clean = _without_ringing(y, a - first, b - first)
        before += np.vdot(y[a - first :], y[a - first :]).real
        after += np.vdot(clean, clean).real
        _add(out, clean, a)
    if 1 - after / max(before, 1e-12) < TAKEN:
        return wav
    out = out[_FFT : _FFT + len(wav)]
    out /= 1.5  # what the squared windows add up to
    return out
