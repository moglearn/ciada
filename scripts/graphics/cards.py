"""The pictures on the home page. Everything in them is output Ciada gave (docs/abilities.json, written by abilities.py) or a figure from docs/benchmarks.json."""
from __future__ import annotations

import html
import json

from common import ROOT

A = json.loads((ROOT / "docs/abilities.json").read_text(encoding="utf-8"))
B = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))
SAID = ("ninety-four hundred", "nine thousand four hundred")  # how the two readers said 9400
esc = html.escape


def speed() -> str:
    """How many times faster than real time each aligner runs, as bars on one scale"""
    runs = {r["key"]: r["times"] for r in B["speed"]["rows"]} | {"many": B["speed"]["ciada"]}
    bar = lambda key, name: f'<li><p><b>{runs[key]}×</b> {name}</p><i style="width:{100 * runs[key] / runs["many"]:.2f}%"></i></li>'
    return f'<ul class="rates">{bar("many", "Ciada")}{bar("mfa", "Montreal Forced Aligner")}{bar("whisperx", "WhisperX")}{bar("mms", "Meta MMS aligner")}{bar("qwen", "Qwen3-ForcedAligner")}</ul>\n'


def numbers() -> str:
    """9400 in the script, and the two ways two readers said it"""
    said = "".join(f'<li><button class="play" type="button" data-src="samples/{r["file"]}" aria-label="Play reader {i + 1}"></button>{SAID[i]}</li>' for i, r in enumerate(A["readings"]))
    return f'<p class="huge" lang="en"><mark>9400</mark></p><ul class="said">{said}</ul>'


def unsaid() -> str:
    """The start of the English sample with a word nobody said"""
    return '<p class="huge" lang="en">' + " ".join(f'<del title="Not said">{esc(w["text"])}</del>' if w["start"] is None else esc(w["text"]) for w in A["unsaid"]["words"][:3]) + "</p>"


def margins() -> str:
    """Two words of the English sample: a line where each ends, and in yellow how far off that may be, at one scale"""
    rows = ""
    for w in A["unsaid"]["words"]:
        if w["start"] is not None and w["text"] in ("both", "and"):
            m = w["margins"][1] * 1000
            rows += f'<li><span>{w["text"]}</span><i><u style="width:{m / 45.2 * 100:.0f}%"></u></i><small>±{m:.0f} ms</small></li>'
    return f'<ul class="huge sure">{rows}</ul>'


def reads() -> str:
    """One word, and how Ciada reads it"""
    _, c, w, ipa = next(r for r in A["words"] if r[0] == "Georgian")
    return f'<p class="huge"><span lang="{c}">{esc(w)}</span><br><span class="dim ipa">{esc("".join(ipa.split()))}</span></p>'


def scripts(count: int = 0, head: bool = False) -> str:
    rows = '<li class="hd"><small>Word</small><small>Read as</small><small>Language</small></li>' if head else ""
    rows += "".join(f'<li><span lang="{c}">{esc(w)}</span><span class="ipa">{esc("".join(ipa.split()))}</span><small>{n}</small></li>' for n, c, w, ipa in A["words"][:count or None])
    return f'<ul class="read">{rows}</ul>'


def slope(slim: bool = False, tall: int = 520) -> str:
    """How the score of each system moves when noise comes in"""
    rows, who = B["noise"]["rows"], [("mfa", "Montreal Forced Aligner"), ("mms", "Meta MMS aligner"), ("ciada", "Ciada")]
    W, H, top, low, high = (420, 430, 30, 30, 85) if slim else (1200, tall, 40, 30, 85)
    left, right = 10, W - (14 if slim else 270)
    x = lambda i: left + (right - left) * i / (len(rows) - 1)
    y = lambda v: top + (H - top - 60) * (high - v) / (high - low)
    out = "".join(f'<line class="up" x1="{x(i):.0f}" x2="{x(i):.0f}" y1="{top - 10}" y2="{H - 50}"/><text class="at" x="{x(i):.0f}" y="{H - 16}" text-anchor="{"start" if i == 0 else "end" if slim and i == len(rows) - 1 else "middle"}">{r["name"]}</text>' for i, r in enumerate(rows))
    for key, name in who:
        if key not in rows[0]:
            continue
        own = " own" if key == "ciada" else ""
        out += f'<path class="ln{own}" d="M{"L".join(f"{x(i):.1f} {y(r[key]):.1f}" for i, r in enumerate(rows))}"/>'
        for i, r in enumerate(rows):
            out += f'<circle class="pt{own}" cx="{x(i):.1f}" cy="{y(r[key]):.1f}" r="{9 if own else 6}"/><text class="v{own}" x="{x(i):.1f}" y="{y(r[key]) - (20 if own else 16):.1f}" text-anchor="{"start" if i == 0 else "end" if i == len(rows) - 1 else "middle"}">{r[key]}</text>'
        if slim:
            out += f'<text class="nm{own}" x="{right}" y="{y(rows[-1][key]) + 30:.1f}" text-anchor="end">{name}</text>'
        else:
            out += f'<text class="nm{own}" x="{right + 26}" y="{y(rows[-1][key]) + 7:.1f}">{name}</text>'
    return f'<svg class="slope{" slim" if slim else ""}" viewBox="0 0 {W} {H}" role="img" aria-label="Share of word edges within 25 ms: ' + "; ".join(f'{n} ' + ", ".join(f'{r["name"].lower()} {r[k]}%' for r in rows) for k, n in reversed(who) if k in rows[0]) + f'">{out}</svg>'


FILES = (("Ciada, every language", 21), ("Montreal Forced Aligner, English", 93), ("WhisperX, English", 378), ("Meta MMS aligner", 1262), ("Qwen3-ForcedAligner", 1836))  # MB to download: MFA's English model and dictionary, WhisperX's default model


def files() -> str:
    """What each aligner has to download, as bars on one scale"""
    size = lambda m: f"{m} MB" if m < 1000 else f"{m / 1000:.2f} GB"
    return '<ul class="rates">' + "".join(f'<li><p><b>{size(m)}</b> {n}</p><i style="width:{100 * m / FILES[-1][1]:.2f}%"></i></li>' for n, m in FILES) + "</ul>"


CARDS = (
    ("", "Handles written numbers", "Leave the digits in the script. Ciada works out how they were said, in 29 languages.", numbers),
    ("", "Catches skipped words", "Ciada marks words that are in the script but were not said.", unsaid),
    ("", "Shows its margin of error", "It is wider where Ciada is less certain. In our tests, three edges in four were inside it.", margins),
    ("", "Needs no dictionary", "Ciada reads words from their spelling, with rules for 102 languages.", reads),
)


def card(ground: str, title: str, text: str, art) -> str:
    return f'<article class="card {ground}"><h3>{title}</h3>\n<p>{text}</p>\n<div class="art">{art()}</div></article>'


def cards() -> str:
    return '<div class="cards">\n' + "\n".join(card(*c) for c in CARDS[:3]) + """
</div>
<div class="also">
<div><h3>Runs in a web page</h3><p>The whole package works in a browser tab, and the recording never leaves it. <a href="demo/">Try&nbsp;it</a></p></div>
<div><h3>Removes room echo</h3><p>Ciada detects echo in a recording and removes it before aligning.</p></div>
<div><h3>Aligns live speech</h3><p><code>ciada.Live</code> aligns audio as it arrives. A word is final about 0.6 seconds after it was said. This part is experimental.</p></div>
</div>"""


SCRIPT = """
const PLAY = '<svg width="13" height="14" viewBox="0 0 15 16" aria-hidden="true"><path d="M2 .8v14.4c0 .5.6.8 1 .5l11-7.2c.4-.3.4-.8 0-1L3 .3c-.4-.3-1 0-1 .5z"/></svg>';
document.querySelectorAll(".said .play").forEach((b) => {
  b.innerHTML = PLAY;
  let a;
  b.onclick = () => { a ||= new Audio(b.dataset.src); a.currentTime = 0; a.play(); };
});"""
