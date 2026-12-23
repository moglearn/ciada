"""The green field behind the cards: docs/assets/gradient.jpg and site/assets/gradient.jpg.

Soft lights on near-black, bent by a slow wave, with a fine grain so that it does not show bands.
"""
from __future__ import annotations

import subprocess
import tempfile

import numpy as np

from common import ROOT

LIGHTS = [  # x, y, width, height, turn, color, strength
    (0.62, -0.05, 0.42, 0.34, 0.35, (6, 92, 66), 1.0),
    (0.84, 0.30, 0.26, 0.42, 0.55, (38, 201, 128), 0.95),
    (1.04, 0.86, 0.26, 0.40, -0.35, (214, 244, 112), 0.95),
    (0.60, 1.10, 0.32, 0.30, 0.10, (9, 110, 92), 0.75),
    (0.12, 1.12, 0.30, 0.24, 0.00, (5, 58, 48), 0.8),
]
BASE = (3, 14, 11)


def field(w: int, h: int, seed: int = 3) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = x / w, y / h
    u = x + 0.055 * np.sin(5.1 * y + 1.2) + 0.02 * np.sin(9 * x + 4 * y)
    v = y + 0.075 * np.sin(4.3 * x + 0.4)
    out = np.ones((h, w, 3), np.float32) * (np.array(BASE, np.float32) / 255) ** 2.2
    for cx, cy, sx, sy, turn, color, power in LIGHTS:
        a, b = u - cx, v - cy
        p, q = a * np.cos(turn) + b * np.sin(turn), -a * np.sin(turn) + b * np.cos(turn)
        g = power * np.exp(-((p / sx) ** 2 + (q / sy) ** 2) * 1.6)[..., None]
        out = out * (1 - g) + g * (np.array(color, np.float32) / 255) ** 2.2
    out = np.clip(out, 0, 1) ** (1 / 2.2)
    grain = np.random.default_rng(seed).normal(0, 0.016, (h, w, 1)).astype(np.float32)
    return (np.clip(out + grain, 0, 1) * 255 + 0.5).astype(np.uint8)


def save(path, w: int, h: int, quality: int = 4) -> None:
    img = field(w, h)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".ppm") as f:
        f.write(f"P6 {w} {h} 255\n".encode() + img.tobytes())
        f.flush()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f.name, "-q:v", str(quality), str(path)], check=True)


if __name__ == "__main__":
    save(ROOT / "docs/assets/gradient.jpg", 1800, 900)
    save(ROOT / "site/assets/gradient.jpg", 1800, 900)
