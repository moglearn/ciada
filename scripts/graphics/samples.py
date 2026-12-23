"""The recordings on the site, with what Ciada returns for them: site/samples/CODE.mp3 and CODE.json.

    python scripts/graphics/samples.py FLEURS_FOLDER_LIST.json

The list gives, for each language code, the path of a FLEURS recording (CC BY 4.0) and its text.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

import ciada
from ciada.audio import load_audio
from common import ROOT

OUT = ROOT / "site/samples"
BARS = 420  # heights drawn for a waveform


def peaks(wav: np.ndarray, n: int = BARS) -> list[float]:
    cut = np.linspace(0, len(wav), n + 1).astype(int)
    p = np.array([np.sqrt(np.mean(wav[a:b] ** 2)) for a, b in zip(cut, cut[1:])])
    return [round(float(v), 3) for v in (p / p.max()) ** 0.8]


def main(listing: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for code, (path, name, text) in json.load(open(listing)).items():
        mp3 = OUT / f"{code}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-af", "loudnorm=I=-18:TP=-2,aresample=24000", "-b:a", "64k", "-map_metadata", "-1", str(mp3)], check=True)
        wav = load_audio(str(mp3))
        a = ciada.align(str(mp3), text, code)
        words = [{"text": w.text, "start": round(w.start, 3), "end": round(w.end, 3), "sounds": [[s.ipa, round(s.start, 3), round(s.end, 3)] for s in w.sounds]} for w in a.words]
        data = {"language": code, "name": name, "text": text, "duration": round(a.duration, 3), "peaks": peaks(wav), "words": words}
        (OUT / f"{code}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(code, f"{a.duration:.1f} s, fit {a.fit:.1f}, widest margin {max(w.end_margin for w in a.words):.3f}", a.warning or "", " | ".join(f"{w.text} {w.start:.2f}" for w in a.words))


if __name__ == "__main__":
    main(sys.argv[1])
