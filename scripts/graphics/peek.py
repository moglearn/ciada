"""The two pages that show through the cards of Ciada and Pronunciada: pronunciada.dev, and Ciada on GitHub.

    python scripts/graphics/peek.py

They are photographs of the live pages, so run this again when either has changed.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from common import ROOT, chrome

PAGES = {  # address, size of the window, and the part that is kept (left, top, width, height), or None for all of it
    "peek-pronunciada.jpg": ("https://pronunciada.dev/", (1280, 760), (0, 122, 1280, 362)),
    "peek-github.jpg": ("https://github.com/moglearn/ciada", (1280, 1100), (0, 70, 1280, 534)),
}

for name, (address, (w, h), part) in PAGES.items():
    with tempfile.TemporaryDirectory() as folder:
        png = Path(folder) / "page.png"
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2", f"--window-size={w},{h}",
                        "--virtual-time-budget=8000", f"--screenshot={png}", address], check=True, capture_output=True)
        if part:
            x, y, cw, ch = (str(2 * v) for v in part)
            subprocess.run(["sips", "-c", ch, cw, "--cropOffset", y, x, str(png)], check=True, capture_output=True)
        subprocess.run(["sips", "--resampleWidth", "1680", "-s", "format", "jpeg", "-s", "formatOptions", "72", str(png), "--out", str(ROOT / "site/assets" / name)], check=True, capture_output=True)
    print(name, (ROOT / "site/assets" / name).stat().st_size)
