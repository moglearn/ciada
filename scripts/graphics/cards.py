"""The ability cards on the home page. Everything in them is output Ciada gave: docs/abilities.json, written by abilities.py."""
from __future__ import annotations

import html
import json

from common import ROOT

A = json.loads((ROOT / "docs/abilities.json").read_text(encoding="utf-8"))
B = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))
SAID = ("“ninety-four hundred”", "“nine thousand four hundred”")  # how the two readers said 9400
esc = html.escape


def bars(peaks: list[float], width: float, mid: float, tall: float, at=lambda i: "") -> str:
    step = width / len(peaks)
    w = min(2.0, step * 0.45)
    return "".join(f'<rect{at(i)} x="{i * step:.1f}" y="{mid - max(1, p * tall):.1f}" width="{w:.1f}" height="{2 * max(1, p * tall):.1f}"/>' for i, p in enumerate(peaks))


def hour(W: int = 1048, bins: int = 300, every: int = 15, cls: str = "") -> str:
    h = A["hour"]
    x, k = W * h["at"] / h["minutes"], len(h["peaks"]) // bins
    peaks = [max(h["peaks"][i:i + k]) for i in range(0, len(h["peaks"]), k)]
    ticks = "".join(f'<text x="{W * m / 60:.0f}" y="176" text-anchor="{"start" if m == 0 else "end" if m == 60 else "middle"}">{m} min</text>' for m in range(0, 61, every))
    return (f'<svg class="wave{cls}" viewBox="0 0 {W} 184" role="img" aria-label="One hour of audio, with the place where the script has {h["unread"]} words nobody read">'
            f'<g class="b">{bars(peaks, W, 92, 52)}</g><line x1="{x:.1f}" x2="{x:.1f}" y1="26" y2="150"/><text class="on" x="{x:.1f}" y="15" text-anchor="middle">{h["unread"]} words nobody read</text>{ticks}</svg>')


def reading(i: int) -> str:
    r = A["readings"][i]
    W, long = 440, max(q["duration"] for q in A["readings"])
    wide, w = W * r["duration"] / long, r["words"][1]
    x = lambda t: t / r["duration"] * wide
    lit = lambda k: ' class="on"' if w["start"] <= (k + 0.5) / len(r["peaks"]) * r["duration"] <= w["end"] else ""
    ipa = "".join(s[0] for s in w["sounds"])
    return (f'<div class="reading"><button class="play" type="button" data-src="samples/{r["file"]}" aria-label="Play reader {i + 1}"></button><div>'
            f'<svg class="wave" viewBox="0 0 {W} 74" role="img" aria-label="Waveform of reader {i + 1}, with 9400 marked"><g class="b">{bars(r["peaks"], wide, 32, 28, lit)}</g>'
            f'<line x1="{x(w["start"]):.1f}" x2="{x(w["start"]):.1f}" y1="0" y2="70"/><line x1="{x(w["end"]):.1f}" x2="{x(w["end"]):.1f}" y1="0" y2="70"/></svg>'
            f'<p><b>{SAID[i]}</b><span class="ipa">{esc(ipa)}</span></p></div></div>')


def unsaid() -> str:
    return '<p class="script" lang="en">' + " ".join(f'<del title="Not said">{esc(w["text"])}</del>' if w["start"] is None else f"<span>{esc(w['text'])}</span>" for w in A["unsaid"]["words"]) + "</p>"


def margins() -> str:
    """Part of the English sample, with the range around each edge drawn where Ciada put it."""
    u = A["unsaid"]
    ws = [w for w in u["words"] if w["start"] is not None and w["text"] in ("mass", "and", "interpersonal")]
    a, b, W = ws[0]["start"] - 0.08, ws[-1]["end"] + 0.08, 440
    x = lambda t: (t - a) / (b - a) * W
    n = len(u["peaks"])
    part = u["peaks"][int(a / u["duration"] * n):int(b / u["duration"] * n) + 1]
    out = f'<g class="b">{bars(part, W, 62, 50)}</g>'
    for w in ws:
        for t, m in zip((w["start"], w["end"]), w["margins"]):
            out += f'<rect class="band" x="{x(t - m):.1f}" y="6" width="{x(t + m) - x(t - m):.1f}" height="112"/><line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="6" y2="118"/>'
        out += f'<text class="w" x="{x((w["start"] + w["end"]) / 2):.1f}" y="142" text-anchor="middle">{w["text"]}</text>'
        out += f'<text x="{x((w["start"] + w["end"]) / 2):.1f}" y="164" text-anchor="middle">±{w["margins"][1] * 1000:.0f} ms</text>'
    return f'<svg class="wave" viewBox="0 0 {W} 170" role="img" aria-label="Three words with the margin on each edge">{out}</svg>'


def scripts() -> str:
    rows = "".join(f'<li><span lang="{c}">{esc(w)}</span><span class="ipa">{esc("".join(ipa.split()))}</span><small>{n}</small></li>' for n, c, w, ipa in A["words"])
    return f'<ul class="read">{rows}</ul>'


def noise() -> str:
    """Clean, with talkers and with hiss: Ciada and MFA on the same recordings."""
    def bar(name, own, v):
        return f'<div class="nb{" own" if own else ""}"><span>{name}</span><i style="--v:{v / 100:.3f}"></i><b>{v}</b></div>'
    return '<div class="noise">' + "".join(f'<div><h4>{r["name"]}</h4>{bar("Ciada", True, r["ciada"])}{bar("MFA", False, r["mfa"])}</div>' for r in B["noise"]["rows"]) + "</div>"


def pictures() -> tuple[str, str]:
    """The hour, and the other cards that show output, for the README."""
    first, *rest = cards().split('<article class="card wide three">')[0].split("<article ")[1:]
    return "<article " + first, "<article " + "<article ".join(rest).replace(' <a href="benchmarks/">How it was tested</a>.', "")


def cards() -> str:
    h = A["hour"]
    marked = (f"Ciada marked all {h['unread']} as never said, and none of the {h['words']:,} that were." if (h["found"], h["wrong"]) == (h["unread"], 0)
              else f"Ciada marked {h['found']} of them as never said, along with {h['wrong']} of the {h['words']:,} that were.")
    loud = ""
    if "noise" in B:
        q, c = B["noise"], {r["key"]: r for r in B["noise"]["rows"]}
        loud = f"""
<article class="card wide"><h3>It keeps working when the room is loud</h3>
<p>We mixed talkers and hiss into {q["clips"]} recordings in {q["languages"]} languages, 10 dB under the speaker. With talkers in the background, Ciada put {c["chatter"]["ciada"]}% of word edges within 25 milliseconds of the reference, and MFA {c["chatter"]["mfa"]}%. Ciada was ahead in all {q["languages"]} languages with either kind of noise. <a href="benchmarks/">How it was tested</a>.</p>
{noise()}</article>"""
    return f"""<div class="cards">
<article class="card wide deep"><h3>An hour of audio in {h["seconds"]} seconds</h3>
<p>Hand it the whole recording and the whole script. This hour is {h["clips"]} English recordings joined into one and aligned in one go on a laptop CPU. We put {h["unread"]} words in the script that nobody read. {marked}</p>
{hour()}{hour(300, 75, 30, " slim")}</article>{loud}
<article class="card"><h3>No dictionary to install</h3>
<p>Type the words as they are written. Ciada works out the sounds itself in 102 languages, and reads other languages letter by letter.</p>
{scripts()}</article>
<article class="card"><h3>The recording decides</h3>
<p>Two people read “9400” and said different things. Ciada tries the ways a number can be said, in 29 languages, and keeps the one it hears.</p>
<div class="readings">{reading(0)}{reading(1)}</div></article>
<article class="card"><h3>It finds words nobody said</h3>
<p>We added two words to this script. With <code>check=True</code>, both came back marked as not said. An added word that sounds like its neighbor can still slip through.</p>
{unsaid()}</article>
<article class="card"><h3>It tells you how sure it is</h3>
<p>Every edge comes with a margin, wider where Ciada is less sure. On the recordings of ten languages we test with, three edges in four were inside theirs.</p>
{margins()}</article>
<article class="card wide three">
<div><h3>In a web page</h3><p>The whole package runs in a browser tab, and the recording never leaves it. <a href="demo/">Try it</a>.</p></div>
<div><h3>In echoey rooms</h3><p>Ciada finds room echo and takes it out before aligning. From a meeting-table microphone, 89.6% of word edges were within 25 ms of its own result on the speaker’s headset.</p></div>
<div><h3>While someone speaks</h3><p><code>ciada.Live</code> aligns audio as it arrives. A word is final about 0.6 seconds after it was said. This part is experimental.</p></div></article>
</div>"""


SCRIPT = """
const PLAY = '<svg width="13" height="14" viewBox="0 0 15 16" aria-hidden="true"><path d="M2 .8v14.4c0 .5.6.8 1 .5l11-7.2c.4-.3.4-.8 0-1L3 .3c-.4-.3-1 0-1 .5z"/></svg>';
document.querySelectorAll(".reading .play").forEach((b) => {
  b.innerHTML = PLAY;
  let a;
  b.onclick = () => { a ||= new Audio(b.dataset.src); a.currentTime = 0; a.play(); };
});"""
