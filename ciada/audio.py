"""Reading audio: anything in, mono float32 at 16 kHz out."""

from __future__ import annotations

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
        wav = wav.astype(np.float32) / float(np.iinfo(wav.dtype).max + 1)
    if wav.ndim == 2:  # [samples, channels] or [channels, samples]: channels is the short side
        wav = wav.mean(axis=1) if wav.shape[0] >= wav.shape[1] else wav.mean(axis=0)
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


def resample(wav: np.ndarray, rate: int) -> np.ndarray:
    if rate == SAMPLE_RATE:
        return wav.astype(np.float32, copy=False)
    from ._resample import resample_poly

    f = Fraction(SAMPLE_RATE, int(rate)).limit_denominator(10000)
    return resample_poly(wav.astype(np.float64), f.numerator, f.denominator).astype(np.float32)


def load_audio(src, sample_rate: int | None = None) -> np.ndarray:
    """Mono float32 audio at 16 kHz in [-1, 1].

    src: a path, the bytes of a file, a file object, an array of samples, or (array, rate).
    sample_rate: the rate of a bare array (16 kHz when not given). Files need the `soundfile`
    package (WAV, FLAC, Ogg, MP3).
    """
    if src is None:
        raise AudioError("audio is None")
    if isinstance(src, tuple) and len(src) == 2 and np.ndim(src[1]) == 0 and np.ndim(src[0]) >= 1:
        wav, rate = _mono_float(src[0]), src[1]
    elif isinstance(src, (np.ndarray, list, tuple)):
        wav, rate = _mono_float(src), sample_rate or SAMPLE_RATE
    else:
        try:
            import soundfile
        except ImportError:
            raise AudioError("reading audio files needs the soundfile package: pip install soundfile") from None
        if isinstance(src, (bytes, bytearray, memoryview)):
            src = io.BytesIO(bytes(src))
        elif isinstance(src, (str, os.PathLike)) and not os.path.isfile(src):
            raise FileNotFoundError(f"audio file not found: {os.fspath(src)}")
        try:
            wav, rate = soundfile.read(src, dtype="float32", always_2d=False)
        except Exception as e:
            raise AudioError(f"could not read the audio: {e}") from None
        wav = _mono_float(wav)
    try:
        ok = float(rate) == int(rate) and 1000 <= int(rate) <= 768000
    except (TypeError, ValueError, OverflowError):
        ok = False
    if not ok:
        raise AudioError(f"sample rate must be a whole number of Hz between 1000 and 768000, got {rate!r}")
    if wav.size == 0:
        return np.zeros(0, np.float32)
    wav = resample(wav, int(rate))
    if float(wav.min()) < -1.0 or float(wav.max()) > 1.0:
        wav = np.clip(wav, -1.0, 1.0)
    return wav  # may be the caller's own array: it is only read


def raise_by(wav: np.ndarray, target: float = -18.0) -> float:
    """What to multiply a quiet recording by to bring its louder parts to `target` dBFS; 1 when it is loud enough.

    The mel bands have a fixed floor, and what a very quiet recording has below it is lost."""
    n = SAMPLE_RATE // 40
    if len(wav) < n:
        return 1.0
    power = np.square(wav[: len(wav) // n * n].reshape(-1, n), dtype=np.float32).mean(1)
    usual, loudest = np.percentile(power, (90, 99))
    level = 10 * np.log10(max(usual, loudest / 10, 1e-20))  # the second when speech is a small part of the recording
    return float(10 ** (min(max(target - level, 0.0), 100.0) / 20))
