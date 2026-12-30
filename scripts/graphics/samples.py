"""The recordings on the site, with what Ciada returns for them: site/samples/CODE.mp3 and CODE.json.

    python scripts/graphics/samples.py FLEURS_FOLDER_LIST.json    new recordings
    python scripts/graphics/samples.py                            the same recordings, aligned again (after a release)

The list gives, for each language code, the path of a FLEURS recording (CC BY 4.0) and its text.
noise.mp3 is the English recording with four of the others talking behind it.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

import ciada
from ciada import formats
from ciada.audio import load_audio
from common import ROOT

OUT = ROOT / "site/samples"
BARS = 420  # heights drawn for a waveform


def peaks(wav: np.ndarray, n: int = BARS) -> list[float]:
    cut = np.linspace(0, len(wav), n + 1).astype(int)
    p = np.array([np.sqrt(np.mean(wav[a:b] ** 2)) for a, b in zip(cut, cut[1:])])
    return [round(float(v), 3) for v in (p / p.max()) ** 0.8]


def result(name: str, code: str, title: str, text: str) -> None:
    """Align site/samples/NAME.mp3 and save what the site shows of it, the files included."""
    mp3 = OUT / f"{name}.mp3"
    a = ciada.align(str(mp3), text, code)
    words = [{"text": w.text, "start": round(w.start, 3), "end": round(w.end, 3), "margin": round(max(w.start_margin, w.end_margin), 3), "sounds": [[s.ipa, round(s.start, 3), round(s.end, 3)] for s in w.sounds]} for w in a.words]
    data = {"language": code, "name": title, "text": text, "duration": round(a.duration, 3), "peaks": peaks(load_audio(str(mp3))), "words": words, "files": {k: write(a) for k, write in formats.WRITERS.items()}}
    (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(name, f"{a.duration:.1f} s, fit {a.fit:.1f}, widest margin {max(w.end_margin for w in a.words):.3f}", a.warning or "", " | ".join(f"{w.text} {w.start:.2f}" for w in a.words))


def noisy(level: float = 7.0) -> None:
    """The English recording with four others talking behind it, level dB under the speaker."""
    voice = load_audio(str(OUT / "en.mp3"))
    others = np.zeros_like(voice)
    for k, code in enumerate(("de", "es", "sw", "vi")):
        x = load_audio(str(OUT / f"{code}.mp3"))
        others += np.resize(np.roll(x, 9000 * k), len(voice)) / np.sqrt(np.mean(x**2))
    others *= np.sqrt(np.mean(voice**2) / np.mean(others**2)) * 10 ** (-level / 20)
    mix = voice + others
    raw = (mix / np.abs(mix).max() * 0.9).astype("<f4").tobytes()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-", "-b:a", "64k", "-map_metadata", "-1", str(OUT / "noise.mp3")], input=raw, check=True)


def main(listing: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if listing:
        for code, (path, name, text) in json.load(open(listing)).items():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-af", "loudnorm=I=-18:TP=-2,aresample=24000", "-b:a", "64k", "-map_metadata", "-1", str(OUT / f"{code}.mp3")], check=True)
            result(code, code, name, text)
    else:
        for file in sorted(OUT.glob("*.json")):
            if file.stem != "noise":
                d = json.loads(file.read_text(encoding="utf-8"))
                result(file.stem, d["language"], d["name"], d["text"])
    if listing or not (OUT / "noise.mp3").exists():
        noisy()
    d = json.loads((OUT / "en.json").read_text(encoding="utf-8"))
    result("noise", "en", "With people talking", d["text"])


if __name__ == "__main__":
    main(*sys.argv[1:2])
