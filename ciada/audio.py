"""Reading audio: anything in, mono float32 at 16 kHz out."""

from __future__ import annotations

import functools
import io
import os
from fractions import Fraction

import numpy as np

SAMPLE_RATE = 16000


class AudioError(ValueError):
    """The audio could not be read."""


def _mono_float(wav) -> np.ndarray:
    wav = np.asarray(wav)
    if wav.dtype == object or not np.issubdtype(wav.dtype, np.number) or np.issubdtype(wav.dtype, np.complexfloating):
        raise AudioError(f"audio samples must be real numbers, got dtype {wav.dtype}")
    if np.issubdtype(wav.dtype, np.unsignedinteger):  # 8-bit WAV data sits around half the range
        half = float(np.iinfo(wav.dtype).max // 2 + 1)
        wav = (wav.astype(np.float64) - half) / half
    elif np.issubdtype(wav.dtype, np.integer):
        full = float(np.iinfo(wav.dtype).max) + 1
        if full > 32768 and wav.size:  # 16- and 24-bit samples are often kept in wider integers (a Python list becomes 64-bit)
            peak = max(-float(wav.min()), float(wav.max()))
            full = next((f for f in (2.0**15, 2.0**23, 2.0**31) if peak <= f), full)
        wav = wav.astype(np.float32) / np.float32(full)
    if wav.ndim == 2:  # [samples, channels] or [channels, samples]: channels is the short side
        wav = _downmix(wav if wav.shape[0] >= wav.shape[1] else wav.T)
    elif wav.ndim != 1:
        raise AudioError(f"expected 1-D or 2-D audio, got shape {wav.shape}")
    wav = wav.astype(np.float32, copy=False)
    if wav.size:
        low, high = float(wav.min()), float(wav.max())  # either is nan or inf if any sample is
        if not (np.isfinite(low) and np.isfinite(high)):
            wav = np.nan_to_num(wav, nan=0.0, posinf=1.0, neginf=-1.0)
            low, high = float(wav.min()), float(wav.max())
        peak = max(-low, high)
        if peak > 4.0:  # integer samples stored as floats
            wav = wav / (32768.0 if peak <= 32768.0 else peak)
    return wav


def _downmix(wav: np.ndarray) -> np.ndarray:
    """[samples, channels] -> the mean of the channels, or the loudest one where the channels cancel
    out (one side wired or processed upside down)."""
    mean = wav.mean(axis=1)
    if wav.shape[1] < 2 or not len(wav):
        return mean
    own = np.array([float(np.var(wav[:, k], dtype=np.float64)) for k in range(wav.shape[1])])
    if float(np.var(mean, dtype=np.float64)) < 0.1 * own.max() / max(1, wav.shape[1] / 2) ** 2:
        return wav[:, int(own.argmax())]
    return mean


def resample(wav: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE:
        return wav.astype(np.float32, copy=False)
    from ._resample import resample_poly

    f = Fraction(SAMPLE_RATE, int(rate)).limit_denominator(10000)
    return resample_poly(wav.astype(np.float64), f.numerator, f.denominator).astype(np.float32)


def check_rate(rate) -> int:
    try:
        ok = float(rate) == int(rate) and 1000 <= int(rate) <= 768000
    except (TypeError, ValueError, OverflowError):
        ok = False
    if not ok:
        raise AudioError(f"sample rate must be a whole number of Hz between 1000 and 768000, got {rate!r}")
    return int(rate)


def load_audio(src, sample_rate: int | None = None) -> np.ndarray:
    """Mono float32 audio at 16 kHz in [-1, 1].

    src: a path, the bytes of a file, a file object, an array of samples, or (array, rate).
    sample_rate: the rate of a bare array (16 kHz when not given). Files need the `soundfile`
    package (WAV, FLAC, Ogg, MP3).
    """
    if src is None:
        raise AudioError("audio is None")
    if hasattr(src, "__array__") and not isinstance(src, (np.ndarray, str, bytes)):  # a tensor
        src = np.asarray(src)
    if isinstance(src, tuple) and len(src) == 2 and np.ndim(src[0]) == 0 and not isinstance(src[1], (int, float)) and np.ndim(src[1]) >= 1:
        src = (src[1], src[0])  # (rate, array), the order scipy.io.wavfile.read gives
    if isinstance(src, tuple) and len(src) == 2 and np.ndim(src[1]) == 0 and np.ndim(src[0]) >= 1:
        wav, rate = _mono_float(src[0]), src[1]
    elif isinstance(src, (np.ndarray, list, tuple)):
        wav, rate = _mono_float(src), SAMPLE_RATE if sample_rate is None else sample_rate
    else:
        try:
            import soundfile
        except ImportError:
            raise AudioError("reading audio files needs the soundfile package: pip install soundfile") from None
        if isinstance(src, (bytes, bytearray, memoryview)):
            src = io.BytesIO(bytes(src))
        elif isinstance(src, (str, os.PathLike)) and not os.path.isfile(src):
            if not os.path.exists(src) or os.path.isdir(src):
                raise FileNotFoundError(f"audio file not found: {os.fspath(src)}")
            with open(src, "rb") as pipe:  # /dev/stdin, <(...): can only be read once, from front to back
                src = io.BytesIO(pipe.read())
        try:
            wav, rate = soundfile.read(src, dtype="float32", always_2d=False)
        except Exception as e:
            hint = ""
            if isinstance(src, (str, os.PathLike)):
                if os.path.getsize(src) == 0:
                    raise AudioError(f"the audio file is empty: {os.fspath(src)}") from None
                if os.fspath(src).lower().endswith((".m4a", ".mp4", ".aac", ".webm", ".wma", ".amr", ".3gp", ".mov", ".mkv")):
                    hint = ". This format is not supported; convert it first, for example: ffmpeg -i in.m4a out.wav"
            raise AudioError(f"could not read the audio: {e}{hint}") from None
        wav = _mono_float(wav)
    rate = check_rate(rate)
    if wav.size == 0:
        return np.zeros(0, np.float32)
    wav = resample(wav, rate)
    peak = max(-float(wav.min()), float(wav.max()))
    if peak > 1.0:  # a float file may go over full scale; brought down whole, nothing is cut off
        wav = wav / np.float32(peak)
    return wav  # may be the caller's own array: it is only read


class Stream:
    """Audio that arrives in chunks of any size, as mono float32 at 16 kHz: the same samples as if it had come whole.

    Resampling every chunk by itself would round each one up to a whole number of samples (a clock
    that runs 0.8 % fast with chunks of 128 at 48 kHz) and leave a seam between chunks."""

    def __init__(self):
        self._rate = None
        self._held = np.zeros(0, np.float32)  # samples still needed, at the rate they came in
        self._skip = 0  # how many output samples of `_held` were given out already
        self._full = 1.0  # what full scale is in the samples as they come

    def feed(self, samples, rate: int | None = None) -> tuple[np.ndarray, float]:
        """-> (new samples, what to multiply those given out before by: 1 but for the moment integers turn out to be kept as floats)"""
        if isinstance(samples, tuple) and len(samples) == 2 and (np.ndim(samples[0]) == 0) != (np.ndim(samples[1]) == 0):
            samples, rate = samples if np.ndim(samples[1]) == 0 else samples[::-1]
        if samples is None or isinstance(samples, (str, os.PathLike)):
            raise AudioError("live audio must be an array of samples")
        if isinstance(samples, (bytes, bytearray, memoryview)):
            raise AudioError("live audio must be an array of samples; for raw 16-bit bytes pass np.frombuffer(chunk, np.int16)")
        wav, again = np.asarray(samples), 1.0
        rate = check_rate(SAMPLE_RATE if rate is None else rate)
        if wav.size and wav.dtype.kind in "if" and wav.dtype.itemsize > 2:
            real = np.abs(wav.astype(np.float64)) <= 2.0**31  # neither NaN, infinite nor beyond any full scale: a broken sample must not set the level
            wav = np.where(real, wav, 0)
            peak = float(np.abs(wav.astype(np.float64)).max())
            sizes = (2.0**15, 2.0**23, 2.0**31) if wav.dtype.kind == "i" or peak > 4 else (1.0,)
            full = max(self._full, next((f for f in sizes if peak <= f), sizes[-1]))
            again, self._full = self._full / full, full
            self._held = self._held * np.float32(again)
            wav = np.clip(wav.astype(np.float64) / full, -4.0, 4.0)
        wav = _mono_float(wav) if wav.size else np.zeros(0, np.float32)
        tail = np.zeros(0, np.float32)
        if self._rate not in (None, rate):
            tail = self.finish()
        self._rate = rate
        if rate == SAMPLE_RATE:
            return np.concatenate([tail, wav]) if len(tail) else wav, again
        self._held = np.concatenate([self._held, wav])
        f = Fraction(SAMPLE_RATE, rate).limit_denominator(10000)
        up, down = f.numerator, f.denominator
        reach = 10 * max(up, down) // up + 1  # input samples the filter sees on either side
        ready = (len(self._held) - reach) // down
        if ready * up <= self._skip:
            return tail, again
        out = resample(self._held, rate)[self._skip : ready * up]
        back = max(0, ready - (reach // down + 1))
        self._held, self._skip = self._held[back * down :], (ready - back) * up
        return np.concatenate([tail, out]), again

    def finish(self) -> np.ndarray:
        """What was held back."""
        if self._rate in (None, SAMPLE_RATE) or not len(self._held):
            return np.zeros(0, np.float32)
        out = resample(self._held, self._rate)[self._skip :]
        self._held, self._skip = np.zeros(0, np.float32), 0
        return out


FLOOR = -65.0  # dBFS: the hiss put under digital silence
_BLOCK = 60 * SAMPLE_RATE  # samples looked at in one go, so that a long recording is not copied whole
DEAD = 1e-9  # mean square (-90 dBFS) under which 10 ms count as digital silence


@functools.lru_cache(maxsize=1)
def _hiss() -> np.ndarray:
    return np.random.default_rng(0).standard_normal(SAMPLE_RATE + 7).astype(np.float32) * np.float32(10 ** (FLOOR / 20))


def with_floor(wav: np.ndarray) -> np.ndarray:
    """The audio with a hiss nobody would hear in place of digital silence.

    Noise gates and editors leave stretches of exact zeros. They are unlike any real pause: the networks
    never met them, and over some seconds of them a sound may be stretched across."""
    n, hiss = SAMPLE_RATE // 100, _hiss()
    whole = len(wav) // n * n
    power = [np.square(wav[a : min(a + _BLOCK, whole)].reshape(-1, n)).mean(1) for a in range(0, whole, _BLOCK)]
    power.append(np.square(wav[whole:]).sum(keepdims=True) / n)  # the last, shorter one
    dead = np.concatenate(power) < DEAD
    if not dead.any():
        return wav
    wav = wav.copy()
    for k in np.flatnonzero(dead):
        part = wav[k * n : (k + 1) * n]
        part += hiss[np.arange(k * n, k * n + len(part)) % len(hiss)]
    return wav


def raise_by(wav: np.ndarray, target: float = -18.0) -> float:
    """What to multiply a quiet recording by to bring its louder parts to `target` dBFS; 1 when it is loud enough.

    The mel bands have a fixed floor, and what a very quiet recording has below it is lost. A constant
    offset and mains hum do not count as loudness."""
    n = SAMPLE_RATE // 40  # 25 ms
    if len(wav) < n:
        return 1.0
    power = []
    for a in range(0, len(wav) // n * n, _BLOCK):
        fast = wav[a : min(a + _BLOCK, len(wav) // n * n)].reshape(-1, n // 40, 40)
        fast = fast - fast.mean(2, keepdims=True)  # 2.5 ms at a time, less its mean: what is above about 200 Hz
        power.append(np.square(fast, dtype=np.float32).mean((1, 2)))
    power = np.concatenate(power)
    usual, loudest = np.percentile(power, (90, 99))
    level = 10 * np.log10(max(usual, loudest / 10, 1e-20))  # the second when speech is a small part of the recording
    return float(10 ** (min(max(target - level, 0.0), 100.0) / 20))
