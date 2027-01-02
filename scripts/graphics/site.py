"""Build the site: python scripts/graphics/site.py [--wheel dist/ciada-X.whl]

Every figure comes from docs/benchmarks.json, every example output from running the package on the recordings in
site/samples. The navigation links only to pages.
"""
from __future__ import annotations

import html
import json
import math
import re
import shutil
import sys

import ciada
from ciada import formats
from cards import cards, scripts, files, slope, speed
from common import ROOT
from kin import kin
from logo import branch, pronunciada, wordmark

SITE, URL, GITHUB = ROOT / "site", "https://ciada.dev/", "https://github.com/moglearn/ciada"
B = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))
NAMES = json.loads((ROOT / "docs/languages.json").read_text(encoding="utf-8"))
AVG, SETS, SPEED = B["average"], sorted(B["sets"], key=lambda r: -r["ciada"]), B["speed"]
PAGES = (("demo", "Demo"), ("benchmarks", "Benchmarks"), ("languages", "Languages"), ("docs", "Docs"))
esc = html.escape
GOOGLE = '<meta name="google-site-verification" content="Z3vToe9JehDiiT6l06SzDgTGIkwVzabWDqPMWbeOEAk">\n'  # shows Google that the site is ours (Search Console)
CSS = re.sub(r"/\*.*?\*/|\n\s*", "", (SITE / "assets/site.css").read_text(encoding="utf-8"), flags=re.S)  # inside each page, so that a page is one request and a deploy cannot pair it with other styles
GH = '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z"/></svg>'
COPY = """<script>document.querySelectorAll(".copy").forEach(b=>b.onclick=()=>navigator.clipboard.writeText(b.dataset.text).then(()=>{b.classList.add("done");setTimeout(()=>b.classList.remove("done"),1600)}).catch(()=>{}))</script>"""

# The other pages are fetched once this one is idle and kept for five minutes (_headers), so that a click on the menu does not wait for the network.
# Chrome also draws the page behind a link the pointer rests on.
AHEAD = """<script type="speculationrules">{"prerender":[{"where":{"selector_matches":".nav a,.pills a"},"eagerness":"moderate"}]}</script><script>addEventListener("load",()=>setTimeout(()=>{if(!navigator.connection?.saveData&&!document.prerendering)document.querySelectorAll(".nav a:not([aria-current])").forEach(a=>fetch(a.href,{priority:"low"}).catch(()=>{}))},300))</script>"""


KIN = kin("ciada")


def page(path: str, title: str, desc: str, body: str, head: str = "", cls: str = "") -> None:
    up = "../" * path.count("/")
    links = "".join(f'<a href="{up}{k}/"{" aria-current=page" if path == k + "/" else ""}>{n}</a>' for k, n in PAGES)
    out = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#ffd60a">
<title>{esc(title)}</title>
<meta name="description" content="{esc(desc)}">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{URL}{path}">
<meta property="og:image" content="{URL}assets/preview-even.jpg">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="Ciada: {esc(TITLE[0].lower() + TITLE[1:])}">
<meta property="og:site_name" content="Ciada">
<meta name="twitter:card" content="summary_large_image">
<link rel="canonical" href="{URL}{path}">
<link rel="icon" href="{up}assets/favicon.svg" type="image/svg+xml">
<link rel="icon" href="{up}assets/icon-192.png" type="image/png" sizes="192x192">
<link rel="apple-touch-icon" href="{up}assets/apple-touch-icon.png">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@300..600&family=Geist+Mono:wght@400..500&family=Inter:opsz,wght@14..32,400..600&display=swap" rel="stylesheet" crossorigin>
<style>{CSS}</style>
{head}</head>
<body{f' class="{cls}"' if cls else ""}>
<header class="top"><div class="in">
  <a class="name" href="{up or "./"}" aria-label="Ciada, home"><img src="{up}assets/logo-light.svg" alt="Ciada" width="92" height="21"></a>
  <nav class="nav" aria-label="Site">{links}</nav>
  <div class="acts"><a class="pill small light" href="{GITHUB}" aria-label="Ciada on GitHub">{GH}GitHub</a></div>
</div></header>
<main>
{body.strip()}
</main>
<footer>
  <div class="f-top">{KIN}
  <nav aria-label="Footer">{links.replace(" aria-current=page", "")}<a href="{GITHUB}">GitHub</a><a href="https://pypi.org/project/ciada/">PyPI</a><a href="https://pronunciada.dev/" data-kin>Pronunciada</a></nav></div>
  <p>Apache-2.0. The speech model is derived from ZIPA small (CC BY 4.0). The sample recordings are from FLEURS (CC BY 4.0). The English reader was trained on the CMU Pronouncing Dictionary, copyright Carnegie Mellon University.</p>
</footer>
{COPY}
{AHEAD}
</body>
</html>
"""
    file = SITE / path / "index.html"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(out, encoding="utf-8")


def install(cls: str = "light") -> str:
    return f'<button class="pill {cls} copy" type="button" data-text="pip install ciada" aria-label="Copy pip install ciada"><code>pip install ciada</code></button>'


LOW, HIGH = 50, 100


def dots(sets=None, avg=None, other=("mfa", "MFA", f"Montreal Forced Aligner {B['mfa_version']}"), low=None, high=None, sources=True) -> str:
    sets, avg, low, high = sets or SETS, avg or AVG, low or LOW, high or HIGH
    at = lambda v: 100 * (v - low) / (high - low)

    def row(r):
        a, b = r[other[0]], r["ciada"]
        who = esc(r["language"]) + (f"<small>{esc(', '.join(filter(None, (r['set'], r['what']))))}</small>" if sources else "")
        return (f'<div class="dr"><div class="who">{who}</div><div class="line" role="img" aria-label="{other[1]} {a}%, Ciada {b}%">'
                f'<i class="gap" style="left:{at(a):.2f}%;width:{at(b) - at(a):.2f}%"></i><i class="dot" style="left:{at(a):.2f}%"></i><i class="dot own" style="left:{at(b):.2f}%"></i>'
                f'<span class="v" style="right:calc({100 - at(a):.2f}% + 15px)">{a}</span><span class="v own" style="left:calc({at(b):.2f}% + 15px)">{b}</span></div></div>')

    return f"""<div class="dots">
<p class="what">Word edges within {B["within_ms"]} ms of the reference. The axis starts at {low}%.</p>
<div class="duo"><p><b>{avg["ciada"]}%</b><span><i class="own"></i>Ciada</span></p><p><b>{avg[other[0]]}%</b><span><i></i>{other[2]}</span></p></div>
{"".join(row(r) for r in sets)}
</div>"""


def run(code: str):
    d = json.loads((SITE / f"samples/{code}.json").read_text(encoding="utf-8"))
    return ciada.align(str(SITE / f"samples/{code}.mp3"), d["text"], code), d["text"]


def through(page: str) -> str:
    """The page that a card leads to. With the pointer on the card, it opens over the other one and the page shows through it (peek.py takes the pictures)."""
    return f'<img class="through" src="assets/peek-{page}.jpg" alt="" loading="lazy">'


BRIDGE = ("Add pronunciation scoring", "Pronunciada is a 20 MB add-on model for Ciada that grades pronunciation in 35 languages. It picks up from what Ciada heard, and scores every sound, every word and the whole sentence.")
A = json.loads((ROOT / "docs/abilities.json").read_text(encoding="utf-8"))
SIZE_MB = 15
BEST = "The most accurate open-source forced aligner"
TITLE = "Pretty good forced alignment"
FA = B["fa_bench"]


def fewer_in_noise() -> int:
    """How many percent fewer word edges Ciada misplaces than MFA, over both kinds of noise"""
    off = lambda who: sum(100 - r[who] for r in B["noise"]["rows"] if r["key"] != "clean")
    return round(100 * (1 - off("ciada") / off("mfa")))


def figures() -> str:
    """The row under the title"""
    cells = [(f"{fewer_in_noise()}%", "fewer errors than MFA in noise"), ("1,000+", "languages"), ("0", "dictionaries needed"), (f"{SIZE_MB} MB", "for all languages"), (f"{SPEED['ciada']}×", "real time on laptop")]
    return '<ul class="figs">' + "".join(f"<li><b>{a}</b><span>{b}</span></li>" for a, b in cells) + "</ul>"


def award() -> str:
    """#1 on FA-Bench between two laurel branches"""
    half = lambda flip: f'<svg viewBox="2.6 -1 54 102" aria-hidden="true"{" class=flip" if flip else ""}>{branch()}</svg>'
    return (f'<a class="award" href="benchmarks/#fa-bench" aria-label="Number 1 of {sum(1 for r in FA["board"] if r[0])} systems on FA-Bench, December 31, 2026, version 0.1.0">{half(False)}'
            f'<span><b>#1</b>FA-Bench<small>Dec 31, 2026</small></span>{half(True)}</a>')


SHORT = {"Cohere Transcribe 2.0 Nano": "Cohere Nano", "Cohere Transcribe 2.0": "Cohere", "Zyphra FuseAlign": "Zyphra", "Meta MMS-FA": "Meta MMS", "Qwen3-FA": "Qwen3", "ElevenLabs-FA": "ElevenLabs", "NVIDIA NeMo-FA": "NVIDIA"}


def field() -> str:
    """Every system on FA-Bench as one bar, from the first to the last: columns, or lying down on a phone"""
    top = FA["board"][0][2]
    bar = lambda n, who, score: f'<li style="--s:{score / top:.4f}" title="{n}. {esc(who)}"{" class=own" if who == "Ciada" else ""}><b>{esc(SHORT.get(who, who))}</b><span>{score:.3f}</span></li>'
    return f'<ol class="field">{"".join(bar(*r) for r in FA["board"] if r[0])}</ol><p class="under">Word timestamp F1 at 20 ms, the average of the four tests.</p>'


def ranking() -> str:
    """The FA-Bench table as it stood on December 31, 2026"""
    line = lambda n, who, score: (f'<li{" class=own" if who == "Ciada" else ""}><i>{n or "–"}</i><b>{esc(who)}</b>'
                                  f'<u aria-hidden="true"><s style="width:{100 * score:.1f}%"></s></u><span>{score:.3f}</span></li>')
    return (f'<div class="board"><div class="cap"><span>FA-Bench, forced alignment, December 31, 2026</span><span>Word F1 at 20 ms</span></div>'
            f'<ol>{"".join(line(*r) for r in FA["board"])}</ol></div>')


PLACE = {"Cohere Transcribe 2.0": "key high", "Cohere Transcribe 2.0 Nano": "left", "nyra-FA": "below", "stable-ts": "below", "WhisperX": "key", "NVIDIA NeMo-FA": "key", "Meta MMS-FA": "key", "Qwen3-FA": "key"}       # where a name goes; a phone shows only the key ones
STACK = {"Ciada": (0, "own key"), "Montreal Forced Aligner": (.014, "key"), "PocketSphinx": (-.005, "key"), "BFA": (-.016, ""), "Fairforth Align": (-.016, ""), "MAPS": (.003, ""), "Meta UnitY2": (0, "")}       # these are all at the left edge, so their names stand in one column, moved by this much


def weigh() -> str:
    """Every aligner on FA-Bench whose files can be downloaded: how large they are, and how well it did, both to scale"""
    wide, top = 4700, .85
    across, up = (lambda mb: f"{100 * mb / wide:.2f}%"), (lambda v: f"{100 * v / top:.2f}%")
    score, sizes = {who: v for _, who, v in FA["board"]}, FA["sizes"]
    assert all(mb > sizes["Ciada"] for who, mb in sizes.items() if who not in ("Ciada", "PocketSphinx"))
    called = {**SHORT, "Montreal Forced Aligner": "MFA", "TorchAudio": "", "WhisperX": "WhisperX", "Fairforth Align": "Fairforth"}
    extra = {"WhisperX": "<span>, TorchAudio</span>"}                  # they share a model and nearly a score
    dot = lambda who, mb: (f'<li class="{"own" if who == "Ciada" else "" if who in STACK else PLACE.get(who, "")}" style="left:{across(mb)};bottom:{up(score[who])}" title="{esc(who)}: {score[who]:.3f}, {mb:.0f} MB">'
                           + ("" if who in STACK else f"<b>{esc(called.get(who, who))}{extra.get(who, '')}</b>") + "</li>")
    names = "".join(f'<b class="{c}" style="bottom:{up(score[who] + move)}">{esc(called.get(who, who))}</b>' for who, (move, c) in STACK.items())
    return (f'<p class="axis">Word F1 at 20 ms</p><div class="plot">{"".join(f"""<i style="bottom:{up(v)}"><s>{v:.1f}</s></i>""" for v in (0, .2, .4, .6, .8))}'
            f'{"".join(f"""<u style="left:{across(1000 * n)}">{n}{" GB" if n else ""}</u>""" for n in range(5))}<ul>{"".join(dot(*r) for r in sorted(sizes.items(), key=lambda r: -r[1]))}</ul><div class="stack" aria-hidden="true">{names}</div></div>'
            f'<p class="under">The size of the English model and dictionary. Ciada is shown as version 0.1.0, which was {sizes["Ciada"]:.0f} MB. It is {SIZE_MB} MB now. <a class="whole" href="benchmarks/#fa-bench">About the sizes</a></p>')


def standing() -> str:
    """FA-Bench in two views"""
    views = (("Accuracy", field()), ("Accuracy and size", weigh()))
    return ('<div class="views"><div class="tabs" role="tablist">' + "".join(f'<button type="button" role="tab" id="view{i}" aria-controls="panel{i}" aria-selected="{str(not i).lower()}"{" tabindex=-1" if i else ""}>{n}</button>' for i, (n, _) in enumerate(views)) + "</div>"
            + "".join(f'<div role="tabpanel" id="panel{i}" aria-labelledby="view{i}"{" hidden" if i else ""}>{v}</div>' for i, (_, v) in enumerate(views)) + "</div>"
            '<script>(()=>{const t=[...document.querySelectorAll(".views [role=tab]")],go=n=>t.forEach((b,i)=>{b.ariaSelected=i==n;b.tabIndex=i==n?0:-1;document.getElementById("panel"+i).hidden=i!=n});'
            't.forEach((b,i)=>{b.onclick=()=>go(i);b.onkeydown=e=>{const d={ArrowRight:1,ArrowLeft:-1}[e.key];if(d){const n=(i+d+t.length)%t.length;go(n);t[n].focus()}}})})()</script>')


def noise_twice() -> bool:
    r = B["noise"]["rows"][0]
    return r["ciada"] >= 2 * r["mms"]


def versus() -> str:
    """What changes from MFA to Ciada, in figures that are measured or can be looked up"""
    c, m = (next(r for r in SPEED["rows"] if r["key"] == k) for k in ("many", "mfa"))
    talk = next(r for r in B["noise"]["rows"] if r["key"] == "chatter")
    rows = (("Word edges within 25 ms, ten languages", f"{AVG['mfa']}%", f"{AVG['ciada']}%"), ("The same with people talking", f"{talk['mfa']}%", f"{talk['ciada']}%"),
            (f"{SPEED['minutes']} minutes of speech on a laptop", f"{m['seconds']} s", f"{c['seconds']} s"), ("Memory of one process", m["memory"], c["memory"]),
            ("Speech models", "One per language", "One for all"), ("Pronouncing dictionaries", "One per language", "None"), ("Install", "conda", "pip"))
    return ('<div class="scroll"><table class="vs"><thead><tr><th></th><th>Montreal Forced Aligner</th><th>Ciada</th></tr></thead><tbody>'
            + "".join(f"<tr><th scope=row>{a}</th><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows) + "</tbody></table></div>")


def home() -> None:
    a, text = run("de")
    words = json.dumps(a.to_dict()["words"][4], ensure_ascii=False, indent=2)
    words = re.sub(r"\{\s+\"ipa\": (.+?),\s+\"start\": (.+?),\s+\"end\": (.+?)\s+\}", r'{ "ipa": \1, "start": \2, "end": \3 }', words)
    outs = [("Table", "ciada clip.mp3 script.txt de", shown(a)), ("SRT", "-o clip.srt", formats.srt(a)), ("WebVTT", "-o clip.vtt, a time before every word", formats.vtt(a)),
            ("Praat", "-o clip.TextGrid, words and sounds", a.to_textgrid()), ("JSON", "-o clip.json, with margins", words), ("CSV", "-o clip.csv", formats.table(a)), ("Audacity", "-o clip.txt, a label track", formats.labels(a))]
    picks = "".join(f'<button type="button" aria-pressed="{str(i == 0).lower()}">{n}<small>{esc(s)}</small></button>' for i, (n, s, _) in enumerate(outs))
    pres = "".join(f'<pre{"" if i == 0 else " hidden"} tabindex="0">{esc(t.rstrip())}</pre>' for i, (_, _, t) in enumerate(outs))
    fewer = round(100 * (AVG["ciada"] - AVG["mfa"]) / (100 - AVG["mfa"]))
    assert B["unseen"]["ciada"] >= 2 * B["unseen"]["mms"] and AVG["ciada"] - B["unseen"]["ciada"] < 2
    assert noise_twice() and len(B["sets"]) == 10 and all(r["ciada"] > r["mfa"] for r in B["sets"])
    noise = {r["key"]: r for r in B["noise"]["rows"]}
    assert noise["chatter"]["ciada"] > noise["clean"]["mfa"]
    h = A["hour"]
    assert (h["found"], h["wrong"]) == (h["unread"], 0)
    ranked = sum(1 for r in FA["board"] if r[0])
    names = "".join(f'<li lang="{c}">{esc(n[1])}</li>' for c, n in sorted(NAMES.items(), key=lambda kv: kv[1][0]))
    body = f"""
<section class="band sun hero"><div class="in">
<div class="head"><h1>{TITLE.replace(" forced", " <br>forced")}</h1>
<div class="pills"><a class="pill dark" href="demo/">Try it in your browser</a>{install()}</div>
{award()}</div>
{figures()}
</div></section>

<section class="band"><div class="in">
<h2>#1 on FA-Bench</h2>
<div class="split"><p class="big">FA-Bench is a public leaderboard for word timestamps in English, with {ranked} systems. Ciada came first in all four of its tests.</p>
<p>Olewave runs the board and tested Ciada itself, on read sentences and on conversations, clean and noisy. These are the scores of December 31, 2026, with version 0.1.0. Newer versions have not been tested there yet. <a class="whole" href="benchmarks/#fa-bench">The full table and a note on tuning</a></p></div>
{standing()}
</div></section>

<section class="band"><div class="in">
<h2>{BEST.replace('open-source', '<span class="whole">open-source</span>')}</h2>
<div class="split"><p class="big">Ciada misplaces <b>{fewer}% fewer</b> word edges than the Montreal Forced Aligner, the field’s standard, and puts <b>twice as many</b> in place as Meta’s.</p>
<p>The test covers ten languages, using recordings that don’t name MFA as the source of their marks. Ciada placed {AVG["ciada"]}% of word edges within 25 milliseconds of the marks, and MFA {AVG["mfa"]}%. Ciada was ahead in all ten. Meta’s aligner was run on a sample of {B["noise"]["clips"]} of the recordings. On the English ones, WhisperX’s alignment step placed {B["whisperx"]["rows"][0][2][0]}%, against {B["whisperx"]["rows"][0][1][0]}% for Ciada. In French, Ciada agreed with a trained phonologist on {B["people"]["rows"][0][1][1]}% of word edges, and a second person on {B["people"]["rows"][2][1][1]}%. <a class="whole" href="benchmarks/#method">How it was measured</a></p></div>
{dots(sources=False)}
</div></section>

<section class="band"><div class="in">
<h2>Resilient to noise</h2>
<div class="split"><p class="big">With people talking in the background, Ciada is still more accurate than MFA is on clean recordings.</p>
<p>MFA loses {noise["clean"]["mfa"] - noise["chatter"]["mfa"]:.0f} points there, and Ciada {noise["clean"]["ciada"] - noise["chatter"]["ciada"]:.0f}. The test has {B["noise"]["clips"]} recordings in ten languages, with noise 10 dB below the speaker. The figures are the share of word edges within 25 milliseconds. Ciada was trained with these kinds of noise added, and the other two were used as released. <a href="benchmarks/#noise">Results by language</a></p></div>
{slope()}{slope(True)}
</div></section>

<section class="band"><div class="in">
<h2>Fast, without a GPU</h2>
<div class="split"><p class="big">Half an hour of speech takes {SPEED["rows"][0]["seconds"]}&nbsp;seconds on a laptop.</p>
<p>The figures are times real time on the processor of an Apple M3 Pro laptop. Ciada ran several recordings at once here. One at a time, it reaches {SPEED["rows"][1]["times"]}×. MFA spends most of this short test starting up, so on a large collection the gap to it is about double. <a class="whole" href="benchmarks/#speed">How it was timed</a></p></div>
{speed()}</div></section>

<section class="band"><div class="in">
<h2>Any language, without a dictionary</h2>
<div class="split"><p class="big">Traditional aligners need a dictionary that spells out how every word sounds. Most of the world’s languages don’t have one.</p>
<p>Ciada works from the spelling instead. It has rules for 102 languages and reads any other written language letter by letter, more than 1,000 in all. Where a word can be pronounced in several ways, it uses the one that fits the recording. Chinese, Cantonese, Japanese and Thai need one more small package to read their script. <a href="languages/">All languages, and how each was checked</a></p></div>
<ul class="names">{names}<li class="more">and any other that is written down</li></ul>
{scripts()}
</div></section>

<section class="band"><div class="in">
<h2>Accurate in untrained languages</h2>
<div class="split"><p class="big">Ciada is <b>nearly as accurate</b> in languages missing from the training data, with {B["unseen"]["ciada"]}% of word edges in place, against {AVG["ciada"]}% in ten major ones.</p>
<p>These are field recordings of seven small languages, with word times corrected by hand. Ciada has no spelling rules for them and reads the words letter by letter, though some settings were chosen with the recordings in view. Meta’s aligner was used as released. MFA is not shown, since every language would need a model and a dictionary. <a class="whole" href="benchmarks/#unseen">How it was measured</a></p></div>
{dots([{**r, "set": r["where"], "what": ""} for r in B["unseen"]["rows"]], B["unseen"], ("mms", "Meta", "Meta’s aligner"), 20, 100)}
</div></section>

<section class="band sun"><div class="in">
<h2>One {SIZE_MB} MB package, 1,000+ languages</h2>
<div class="split"><p class="big">Every model is inside the package. It runs offline on an ordinary CPU, without PyTorch.</p>
<p>Size of the models. MFA and WhisperX need another one for each language.</p></div>
{files()}
</div></section>

<section class="band"><div class="in">
<h2>Compared with MFA</h2>
{versus()}
<p class="note">The first four rows were measured, speed and memory on an Apple M3 Pro. <a href="benchmarks/">Details</a></p>
</div></section>

<section class="band"><div class="in">
<h2>Made for real recordings</h2>
{cards()}
</div></section>

<section class="band"><div class="in">
<h2>One command</h2>
<div class="outs"><div class="pick" role="group" aria-label="Kind of file">{picks}</div><div>{pres}</div></div>
</div></section>

<section class="band"><div class="in">
<h2>{BRIDGE[0]}</h2><p class="lead">{BRIDGE[1]} <a href="https://pronunciada.dev/">See Pronunciada</a></p>
<div class="join">
<div class="lo">{through("github")}<div class="label">{wordmark("#000")}<b>{SIZE_MB} MB</b><p>finds when each sound was said</p></div></div>
<div class="up">{through("pronunciada")}<div class="label">{wordmark("#fff", "Pronunciada", pronunciada)}<b>20 MB</b><p>scores how well each sound was said</p></div></div><i aria-hidden="true"></i>
<a class="to-lo" href="{GITHUB}" aria-label="Ciada on GitHub"></a><a class="to-up" href="https://pronunciada.dev/" aria-label="Pronunciada"></a></div>
</div></section>

<section class="band sun last"><div class="in"><h2>Align your first recording</h2><div class="pills">{install()}<a class="pill dark" href="docs/">Read the docs</a></div></div></section>
<script type="module">
const p = [...document.querySelectorAll(".outs .pick button")], t = document.querySelectorAll(".outs pre");
p.forEach((b, i) => b.onclick = () => p.forEach((c, k) => {{ c.setAttribute("aria-pressed", k === i); t[k].hidden = k !== i; }}));
</script>"""
    ld = {"@context": "https://schema.org", "@type": "SoftwareApplication", "name": "Ciada", "url": URL, "applicationCategory": "DeveloperApplication", "operatingSystem": "macOS, Linux, Windows", "softwareVersion": ciada.__version__,
          "description": "Open-source forced aligner for more than 1,000 languages, 102 of them built in.", "license": "https://www.apache.org/licenses/LICENSE-2.0", "downloadUrl": "https://pypi.org/project/ciada/", "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}, "sameAs": [GITHUB]}
    page("", f"Ciada: {TITLE[0].lower()}{TITLE[1:]}", "The most accurate open-source forced aligner across languages. 1,000+ languages, no dictionaries, one 15 MB model.", body, GOOGLE + f'<script type="application/ld+json">{json.dumps(ld)}</script>\n', "home")


def shown(a) -> str:
    from ciada.__main__ import shown as table

    return table(a)


SAMPLES = (("en", "English"), ("noise", "With people talking"), ("zh", "Mandarin"), ("es", "Spanish"), ("de", "German"), ("ko", "Korean"), ("ru", "Russian"), ("sw", "Swahili"))
OUTPUTS = (("words", "Words"), (".srt", "SRT"), (".vtt", "WebVTT"), (".textgrid", "TextGrid"), (".json", "JSON"), (".csv", "CSV"), (".txt", "Audacity"))


def demo() -> None:
    samples = "".join(f'<button type="button" data-name="{c}" aria-pressed="{str(c == "en").lower()}">{n}</button>' for c, n in SAMPLES)
    outputs = "".join(f'<button type="button" data-kind="{k}" aria-pressed="{str(k == "words").lower()}">{n}</button>' for k, n in OUTPUTS)
    body = f"""
<section class="demo">
<h1>Try it in your browser</h1>
<p class="lead">Pick a sample or use your own recording. Ciada runs in this tab, and nothing is uploaded.</p>
<div class="samples" role="group" aria-label="Recording">{samples}<button type="button" data-name="own" class="own" aria-pressed="false">Your recording</button></div>
<div class="clip stage">
<div class="lane"></div>
<div class="drop" hidden><div><div class="pills"><button class="pill dark" id="pick" type="button">Choose a file</button><button class="pill light" id="mic" type="button">Record</button></div><p id="what">or drop one here</p></div></div>
<input id="file" type="file" accept="audio/*,video/mp4" hidden>
<div class="foot"><button class="play" type="button" aria-label="Play"></button><p id="note" role="status"></p><button class="pill dark" id="live" type="button">Align it live</button><button class="pill light" id="other" type="button" hidden>Change recording</button></div>
<div class="meter" hidden><i></i></div>
<audio></audio>
</div>
<div class="bench">
<div class="side"><label for="text">Transcript</label><textarea id="text" spellcheck="false" placeholder="The words as spoken"></textarea>
<label for="lang">Language</label><select id="lang">{"".join(f'<option value="{c}"{" selected" if c == "en" else ""}>{esc(n[0])}</option>' for c, n in sorted(NAMES.items(), key=lambda kv: kv[1][0]) if c not in ("ja", "th", "yue"))}<option value="und">Another language (Latin letters)</option></select>
<div class="go"><button class="pill dark" id="go" type="button" disabled>Align</button><p id="say" role="status"></p></div></div>
<div class="side"><div class="kinds"><div class="samples" role="group" aria-label="Output">{outputs}</div></div>
<div class="view"><div class="scroll" id="words"><table><thead><tr><th>Word</th><th class="n">Start</th><th class="n">End</th><th class="n">Margin</th><th>Sounds</th></tr></thead><tbody></tbody></table></div><pre id="file-text" hidden tabindex="0"></pre><p id="none" hidden>The result will appear here.</p></div>
<div class="pills save" hidden><button class="pill small light" id="copy" type="button">Copy</button><a class="pill small light" id="save">Download</a></div></div>
</div>
<p class="note">Aligning live downloads about 25 MB the first time. For a language that is not listed, choose “Another language”. Japanese, Thai and Cantonese require the Python package.</p>
</section>
<script type="module" src="demo.js"></script>"""
    page("demo/", "Forced alignment online: Ciada in your browser", "Align a recording with its transcript online, word by word. Free, and it runs in your browser, so nothing is uploaded.", body, '<link rel="preload" href="../samples/en.json" as="fetch" crossorigin>\n')


def benchmarks() -> None:
    fast = f"""<section id="speed"><div class="intro"><h2>Speed</h2><p>{esc(SPEED["how"])}</p></div>
<div class="scroll"><table><thead><tr><th>System</th><th class="n">Time for {SPEED["minutes"]} minutes of speech</th><th class="n">RTFx</th><th class="n">Peak memory of one process</th></tr></thead><tbody>
{"".join(f'<tr><td>{esc(r["name"])}</td><td class="n">{r["seconds"]} s{r.get("of", "")}</td><td class="n">{r["times"]}×</td><td class="n">{r["memory"]}</td></tr>' for r in SPEED["rows"])}</tbody></table></div></section>"""
    u, by = B["unseen"], {r["key"]: r for r in B["noise"]["rows"]}
    lost = lambda k, c: round(by["clean"][k] - by[c][k])
    q, own = B["noise"], (("ciada", "Ciada"), ("mfa", "MFA"), ("mms", "Meta"))
    heads = "".join(f'<th class="n">{esc(r["name"]) + ", " if k == "ciada" else ""}{n}</th>' for r in q["rows"] for k, n in own)
    limits = "".join(f'<tr><td>{n}, {r["name"][0].lower() + r["name"][1:]}</td>{"".join(f'<td class="n">{v}</td>' for v in r["within"][k])}</tr>' for r in q["rows"] for k, n in own)
    loud = f"""<section id="noise"><div class="intro"><h2>Resilient to noise</h2><p>In noise, Ciada loses {lost("ciada", "hiss")} to {lost("ciada", "chatter")} points and MFA loses {lost("mfa", "chatter")} to {lost("mfa", "hiss")}. Meta’s aligner is stable, from a clean score of {by["clean"]["mms"]}%. Over both kinds of noise, Ciada misplaces {fewer_in_noise()}% fewer word edges than MFA.</p><p>{esc(q["how"])}</p><p>{esc(q["mms"])}</p></div>
<div class="scroll"><table><thead><tr><th>Language</th>{heads}</tr></thead><tbody>
{"".join(f'<tr><td>{esc(k)}</td>{"".join(f'<td class="n">{v}</td>' for v in vs)}</tr>' for k, vs in q["sets"])}
<tr><td><b>Average of {q["languages"]}</b></td>{"".join(f'<td class="n"><b>{r[k]}</b></td>' for r in q["rows"] for k, _ in own)}</tr></tbody></table></div>
<div class="scroll" style="margin-top:56px"><table><thead><tr><th>Average of {q["languages"]}</th><th class="n">Within 25 ms</th><th class="n">50 ms</th><th class="n">100 ms</th></tr></thead><tbody>{limits}</tbody></table></div></section>"""
    new = f"""<section id="unseen"><div class="intro"><h2>Untrained languages</h2><p>{esc(u["how"])}</p><p>MFA is not included because it needs a model and a dictionary for each language. <a href="../languages/">Results by language</a></p></div>
<div class="scroll"><table><thead><tr><th></th><th class="n">Within 25 ms</th><th class="n">50 ms</th><th class="n">100 ms</th></tr></thead><tbody>
{"".join(f'<tr><td>{n}</td>{"".join(f'<td class="n">{v}</td>' for v in u["within"][k])}</tr>' for k, n in (("ciada", "Ciada, from spelling"), ("sounds", "Ciada, from linguists’ transcriptions"), ("mms", "Meta MMS")))}</tbody></table></div></section>"""
    h = B["people"]
    people = f"""<section id="people"><div class="intro"><h2>Against people</h2><p>{text(h["how"])}</p></div>
<div class="scroll"><table><thead><tr><th></th>{"".join(f'<th class="n">{t}</th>' for t in ("Within 10 ms", "25 ms", "50 ms", "100 ms"))}</tr></thead><tbody>
{"".join(f'<tr><td>{esc(n)}</td>{"".join(f'<td class="n">{v}</td>' for v in r)}</tr>' for n, r in h["rows"])}</tbody></table></div></section>"""
    x = B["whisperx"]
    wx = f"""<section id="whisperx"><div class="intro"><h2>WhisperX</h2><p>{esc(x["how"])}</p></div>
<div class="scroll"><table><thead><tr><th>Recordings</th>{"".join(f'<th class="n">{t}, Ciada</th><th class="n">WhisperX</th>' for t in ("Within 25 ms", "50 ms", "100 ms"))}</tr></thead><tbody>
{"".join(f'<tr><td>{esc(n)}</td>{"".join(f'<td class="n">{a}</td><td class="n">{b}</td>' for a, b in zip(c, w))}</tr>' for n, c, w in x["rows"])}</tbody></table></div></section>"""
    f = B["fa_bench"]
    board = f"""<section id="fa-bench"><div class="intro"><h2>FA-Bench</h2><p>{text(f["how"])}</p></div>
{ranking()}
<div class="scroll" style="margin-top:56px"><table><thead><tr><th>By recordings</th><th class="n">Ciada 0.1.0</th><th class="n">Quebec, second place</th></tr></thead><tbody>
{"".join(f'<tr><td>{esc(n)}</td><td class="n">{c:.3f}</td><td class="n">{q:.3f}</td></tr>' for n, c, q in f["rows"])}
<tr><td><b>Average</b></td>{"".join(f'<td class="n"><b>{v:.3f}</b></td>' for v in f["mean"])}</tr></tbody></table></div>
<div class="intro" style="margin:32px 0 0"><p>{esc(f["score"])} {esc(f["note"])}</p><p>{esc(f["sizes_how"])}</p></div></section>"""
    body = f"""
<section><h1>Benchmarks</h1>
<p class="lead">Ciada places {AVG["ciada"]}% of word edges within 25 milliseconds of the reference, averaged over ten languages. The Montreal Forced Aligner (MFA) places {AVG["mfa"]}%.</p>
{dots()}</section>
{people}
{loud}
{wx}
{board}
{new}
{fast}
<section id="method" style="margin-bottom:96px"><div class="intro"><h2>Method</h2>
{"".join(f"<p>{esc(t)}</p>" for t in B["method"])}
<p><a href="{GITHUB}/blob/main/docs/TRAINING-DATA.md">Training data</a> lists the sets that influenced any choices.</p></div></section>"""
    page("benchmarks/", "Ciada benchmarks", f"Ciada places {AVG['ciada']}% of word edges within 25 ms of the reference on ten independently marked sets. The Montreal Forced Aligner places {AVG['mfa']}%.", body)


HAND = "ar yue fr el ja ko zh ru es ta th ur vi".split()
HEARD, MARKED = "fa ps sd he".split(), "pt sv de nl it".split()


def languages() -> None:
    u = B["unseen"]
    more = {"zh": "ciada[zh]", "yue": "ciada[yue]", "ja": "ciada[ja]", "th": "ciada[th]"}
    seen = {"en", *HAND, *MARKED}
    items = "".join(f'<li{" class=ok" if c in seen else ""}><b>{esc(n[0])}</b><span lang="{c}">{esc(n[1]) if n[1] != n[0] else ""}</span><code>{c}</code></li>' for c, n in sorted(NAMES.items(), key=lambda kv: kv[1][0]))
    body = f"""
<section><h1>One model, every language</h1>
<p class="lead">Traditional aligners need a separate model and dictionary for each language. Ciada uses one {SIZE_MB} MB model for all of them.</p>
<div class="intro"><p>That covers more than 1,000 languages: {len(NAMES)} have their own spelling rules, and the rest are read letter by letter. A new language needs no dictionary, no training and no hand-marked audio. Ciada was never trained on Yucatec Maya, but it can align that too:</p>
<pre>ciada recording.mp3 script.txt yua</pre></div></section>

<section><div class="intro"><h2>Untrained languages</h2>
<p>On seven languages outside its training data, Ciada places {u["ciada"]}% of word edges within 25 milliseconds. Meta’s aligner, a 1.26 GB model for over 1,100 languages, places {u["mms"]:.1f}%.</p></div>
{dots([{**r, "set": r["where"], "what": ""} for r in u["rows"]], {"ciada": u["ciada"], "mms": u["mms"]}, ("mms", "Meta MMS", "Meta MMS aligner"), 20)}
<p class="note" style="margin-top:22px">{u["clips"]} field recordings from <a href="https://doreco.info/">DoReCo</a>, with word times corrected by hand. Some settings, such as the sound assigned to each letter, were chosen with these recordings in view, so results on a new language may be slightly lower. Meta’s marks tend to begin late and end early. Within 100 ms, it reaches {u["within"]["mms"][2]}% and Ciada {u["within"]["ciada"][2]:.1f}%.</p></section>

<section style="margin-bottom:96px"><div class="intro"><h2>{len(NAMES)} supported languages</h2>
<p>Ciada includes spelling rules for these languages. A black dot marks the {len(seen)} tested against word edges that people placed or corrected. For the others, only the fit between the reading and real recordings has been checked. <a href="{GITHUB}/blob/main/docs/LANGUAGES.md">Details by language</a></p></div>
<ul class="all">{items}</ul>
<div class="intro" style="margin:56px 0 0"><p>{", ".join(f"{esc(NAMES[c][0])} (<code>{more[c]}</code>)" for c in list(more)[:3])} and {esc(NAMES["th"][0])} (<code>{more["th"]}</code>) need an additional package. So do unlisted languages in other scripts (<code>ciada[any]</code>).</p>
<p>Arabic, Urdu, Persian, Pashto, Sindhi and Hebrew are written without short vowels, so Ciada infers them from the recording. Accuracy is lower where spelling is far from sound, as in Danish, Irish, Welsh and Norwegian.</p></div></section>"""
    page("languages/", "Ciada languages: one model for every language", f"Ciada aligns any written language with one {SIZE_MB} MB model and no dictionary: {u['ciada']}% of word edges within 25 ms on seven languages outside its training data, and {len(NAMES)} supported languages.", body)


def text(t: str) -> str:
    """One paragraph of Markdown"""
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(t))
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)


def blocks(md: str) -> str:
    parts = re.split(r"```\w*\n(.*?)```", md, flags=re.S)
    return "".join(f"<pre>{esc(p.rstrip())}</pre>" if i % 2 else "".join(f"<p>{text(q)}</p>" for q in p.strip().split("\n\n") if q) for i, p in enumerate(parts))


def rows(sections: list) -> str:
    return "".join(f"<div><h2 id=\"{re.sub(r'[^a-z0-9]+', '-', h.lower()).strip('-')}\">{text(h)}</h2><div>{blocks(b)}</div></div>\n" for h, b in sections)


def docs() -> None:
    """docs/GUIDE.md as a page: one row for each of its headings"""
    first, *rest = (ROOT / "docs/GUIDE.md").read_text(encoding="utf-8").split("\n## ")
    _, lead, install = first.split("\n\n", 2)
    body = f"""
<section style="margin-bottom:96px"><h1>Docs</h1>
<p class="lead">{text(lead)}</p>
<div class="rows">
{rows([("Install", install)] + [r.split("\n", 1) for r in rest])}</div></section>"""
    page("docs/", "Ciada docs", "Install Ciada and align a recording in any language from a terminal, from Python or in a web page.", body)


# docs/guides/NAME.md, the title a search shows, and the line under it
GUIDES = (("word-timestamps", "Word timestamps for a transcript you already have", "Get the start and end of every word from a recording and its text. Free and open source, in Python, a terminal or the browser."),
          ("transcript-to-srt", "Turn a transcript into SRT subtitles", "Make an SRT or WebVTT file from a script and its recording. Free and open source, and it runs on your computer or in the browser."),
          ("praat-textgrid", "Make a Praat TextGrid from audio and text", "Mark every word and sound of a recording in a Praat TextGrid, in more than 1,000 languages and without a dictionary."),
          ("mfa-alternative", "An alternative to the Montreal Forced Aligner", "Ciada and MFA compared: accuracy, noise, speed, memory, installation, and when MFA is the better choice."))


def guides() -> None:
    for name, title, desc in GUIDES:
        first, *rest = (ROOT / f"docs/guides/{name}.md").read_text(encoding="utf-8").split("\n## ")
        head, lead, *more = first.strip().split("\n\n", 2)
        extra = f'<div style="margin:0 0 72px">{versus()}</div>' if more and more[0].strip() == "<!-- comparison -->" else ""
        others = "".join(f'<li><a href="../{n}/">{t}</a></li>' for n, t, _ in GUIDES if n != name)
        body = f"""
<section class="guide"><h1>{esc(head[2:])}</h1>
<p class="lead">{text(lead)}</p>
<div class="pills"><a class="pill dark" href="../../demo/">Try it in your browser</a><a class="pill light" href="{GITHUB}">{GH}GitHub</a></div>
{extra}<div class="rows">
{rows([r.split("\n", 1) for r in rest])}<div><h2>More guides</h2><div><ul>{others}</ul></div></div>
</div></section>"""
        ld = {"@context": "https://schema.org", "@type": "TechArticle", "headline": title, "description": desc, "url": f"{URL}guides/{name}/", "about": "Ciada"}
        page(f"guides/{name}/", title if name == "mfa-alternative" else f"{title} | Ciada", desc, body, f'<script type="application/ld+json">{json.dumps(ld)}</script>\n')


def missing() -> None:
    page("404/", "Ciada: page not found", "This page does not exist.", '<section style="margin-bottom:200px"><h1>Page not found</h1><p class="lead">The address may have changed. <a href="/">Go to the start page</a>.</p></section>')
    text = (SITE / "404/index.html").read_text(encoding="utf-8").replace('href="../', 'href="/').replace('src="../', 'src="/').replace(f'<link rel="canonical" href="{URL}404/">\n', "")
    (SITE / "404.html").write_text(text, encoding="utf-8")
    shutil.rmtree(SITE / "404")


def engine(wheel: str) -> None:
    out = SITE / "engine"
    out.mkdir(exist_ok=True)
    for f in ("index.js", "python.js", "models.js"):
        shutil.copy(ROOT / "web" / f, out / f)
    for old in out.glob("*.whl"):
        old.unlink()
    name = f"ciada-{ciada.__version__}-py3-none-any.whl"
    assert wheel.endswith("/" + name) or wheel == name, f"{wheel} is not {name}"
    shutil.copy(wheel, out / name)


def addresses() -> None:
    """What goes with the pages: robots.txt, the site map and the headers"""
    every = ["", *(k + "/" for k, _ in PAGES), *(f"guides/{n}/" for n, _, _ in GUIDES)]
    (SITE / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {URL}sitemap.xml\n")
    (SITE / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' + "".join(f"<url><loc>{URL}{p}</loc></url>" for p in every) + "</urlset>\n")
    # every page is isolated as the demo has to be: a browser starts a new process between a page that is and one that is not
    (SITE / "_headers").write_text("/*\n  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n/engine/*\n  Cross-Origin-Resource-Policy: same-origin\n"
        + "".join(f"/{p}\n  Cache-Control: public, max-age=300\n" for p in every)
        + "".join(f"/assets/{n}\n  Cache-Control: public, max-age=604800\n" for n in ("logo-light.svg", "pronunciada-field.jpg", "peek-github.jpg", "peek-pronunciada.jpg")))


if __name__ == "__main__":
    for build in (home, demo, benchmarks, languages, docs, guides, missing):
        build()
    if "--wheel" in sys.argv:
        engine(sys.argv[sys.argv.index("--wheel") + 1])
    addresses()
    print("site built")
