import numpy as np

from ciada import echo


def speechlike(seconds=6, seed=0):
    """Bursts of noise with sharp ends and pauses between them."""
    rng = np.random.default_rng(seed)
    n = int(16000 * seconds)
    on = np.repeat(rng.random(n // 1600 + 1) < 0.6, 1600)[:n]
    return (0.1 * rng.standard_normal(n) * on + 1e-4 * rng.standard_normal(n)).astype(np.float32)


def room(x, t60=0.6, seed=1):
    k = np.arange(int(16000 * t60))
    h = np.random.default_rng(seed).standard_normal(len(k)) * np.exp(-6.9 * k / len(k)) * 0.1
    h[0] = 1.0
    n = len(x) + len(h)
    return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(h, n), n)[: len(x)].astype(np.float32)


def test_transform_and_back():
    for n in (96000, 96001, 95871):
        x = speechlike()[:n]
        steps = echo._steps(len(x))
        out = np.zeros((steps + 4) * echo._HOP, np.float32)
        for a, b in ((0, 300), (300, 301), (301, steps)):
            echo._add(out, echo._spectrum(x, a, b), a)
        assert np.abs(out[echo._FFT :][: len(x)] / 1.5 - x).max() < 1e-5


def test_sound_without_echo_is_left_alone():
    x = speechlike()
    assert echo.reduce_echo(x) is x


def test_short_and_silent_sound():
    for x in (np.zeros(1600, np.float32), np.zeros(48000, np.float32), speechlike(0.2)):
        y = echo.reduce_echo(x)
        assert len(y) == len(x) and np.isfinite(y).all()


def test_echo_gets_weaker():
    x = speechlike()
    y = room(x)
    z = echo.reduce_echo(y)
    assert z is not y
    assert np.mean((z - x) ** 2) < 0.9 * np.mean((y - x) ** 2)
    assert len(z) == len(y) and z.dtype == np.float32 and np.isfinite(z).all()
