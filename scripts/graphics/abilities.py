"""Real examples for the ability cards: docs/abilities.json and the recordings that go with them.

    python scripts/graphics/abilities.py LIST.json

LIST.json gives FLEURS recordings (CC BY 4.0): {"two_readings": [[path, text], [path, text]], "hour": {"wav": path, ...}}.
Everything drawn on the site from this file is what Ciada returned.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

import ciada
from ciada.audio import load_audio
from common import ROOT
from samples import peaks

OUT = ROOT / "site/samples"
UNSAID = "The modern Internet often combines elements of both mass and interpersonal communication."
WORDS = [("Hindi", "hi", "नमस्ते"), ("Georgian", "ka", "გამარჯობა"), ("Vietnamese", "vi", "cảm ơn"), ("Amharic", "am", "ሰላም"), ("Welsh", "cy", "Llanelli"), ("Greek", "el", "καλημέρα")]


def words(a) -> list[dict]:
    return [{"text": w.text, "start": w.start and round(w.start, 3), "end": w.end and round(w.end, 3), "margins": [w.start_margin, w.end_margin] if w.said else None,
             "sounds": [[s.ipa, round(s.start, 3), round(s.end, 3)] for s in w.sounds] if w.said else []} for w in a.words]


def main(listing: str) -> None:
    src = json.load(open(listing)); out: dict = {"readings": []}
    for i, (path, text) in enumerate(src["two_readings"]):
        a = ciada.align(path, text, "en")
        k = next(i for i, w in enumerate(a.words) if w.text == "9400")
        t0, t1 = a.words[k - 1].start - 0.06, a.words[k + 1].end + 0.06
        mp3 = OUT / f"reading-{i + 1}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", path, "-ac", "1", "-af", "loudnorm=I=-18:TP=-2,aresample=24000", "-b:a", "64k", "-map_metadata", "-1", str(mp3)], check=True)
        wav = load_audio(path)[int(t0 * 16000):int(t1 * 16000)]
        part = [dict(w, start=round(w["start"] - t0, 3), end=round(w["end"] - t0, 3), sounds=[[s, round(x - t0, 3), round(y - t0, 3)] for s, x, y in w["sounds"]]) for w in words(a)[k - 1:k + 2]]
        out["readings"].append({"file": mp3.name, "duration": round(t1 - t0, 3), "peaks": peaks(wav, 110), "words": part})
        print(mp3.name, [(w["text"], " ".join(s[0] for s in w["sounds"])) for w in part])
    en = OUT / "en.mp3"; wav = load_audio(str(en))
    a = ciada.align(str(en), UNSAID, "en", check=True)
    out["unsaid"] = {"file": "en.mp3", "duration": round(a.duration, 3), "peaks": peaks(wav, 260), "words": words(a)}
    print([w.text for w in a.words if not w.said])
    out["words"] = [[name, code, w, " ".join(ciada.aligner._spell([w], code)[0])] for name, code, w in WORDS]
    h = src["hour"]; x = load_audio(h["wav"])
    out["hour"] = {"minutes": round(len(x) / 16000 / 60), "peaks": peaks(x, 300), **{k: h[k] for k in ("at", "unread", "found", "seconds", "clips", "words", "wrong")}}
    (ROOT / "docs/abilities.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
