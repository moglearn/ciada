"""Build the site: python scripts/graphics/site.py [--wheel dist/ciada-X.whl]

Every figure comes from docs/benchmarks.json, every example output from running the package on the recordings in
site/samples. The navigation links only to pages.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import sys

import ciada
from ciada import formats
from cards import SCRIPT, cards
from common import ROOT
from kin import kin

SITE, URL, GITHUB = ROOT / "site", "https://ciada.dev/", "https://github.com/moglearn/ciada"
B = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))
NAMES = json.loads((ROOT / "docs/languages.json").read_text(encoding="utf-8"))
AVG, SETS, SPEED = B["average"], sorted(B["sets"], key=lambda r: -r["ciada"]), B["speed"]
PAGES = (("demo", "Demo"), ("benchmarks", "Benchmarks"), ("languages", "Languages"), ("docs", "Docs"))
esc = html.escape
GH = '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z"/></svg>'
COPY = """<script>document.querySelectorAll(".copy").forEach(b=>b.onclick=()=>navigator.clipboard.writeText(b.dataset.text).then(()=>{b.classList.add("done");setTimeout(()=>b.classList.remove("done"),1600)}).catch(()=>{}))</script>"""


KIN = kin("ciada")


def page(path: str, title: str, desc: str, body: str, head: str = "") -> None:
    up = "../" * path.count("/")
    links = "".join(f'<a href="{up}{k}/"{" aria-current=page" if path == k + "/" else ""}>{n}</a>' for k, n in PAGES)
    out = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(desc)}">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="website">
<meta property="og:url" content="{URL}{path}">
<meta property="og:image" content="{URL}assets/social.jpg">
<meta name="twitter:card" content="summary_large_image">
<link rel="canonical" href="{URL}{path}">
<link rel="icon" href="{up}assets/favicon.svg" type="image/svg+xml">
<link rel="icon" href="{up}assets/icon-192.png" type="image/png" sizes="192x192">
<link rel="apple-touch-icon" href="{up}assets/apple-touch-icon.png">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@300..600&family=Geist+Mono:wght@400..500&family=Inter:opsz,wght@14..32,400..600&display=swap" rel="stylesheet" crossorigin>
<link rel="stylesheet" href="{up}assets/site.css">
{head}</head>
<body>
<header class="top"><div class="in">
  <a class="name" href="{up or "./"}" aria-label="Ciada, home"><img src="{up}assets/logo-light.svg" alt="Ciada"></a>
  <nav class="nav" aria-label="Site">{links}</nav>
  <div class="acts"><a class="pill small light" href="{GITHUB}" aria-label="Ciada on GitHub">{GH}GitHub</a></div>
</div></header>
<main>
{body.strip()}
<footer>
  <div class="f-top">{KIN}
  <nav aria-label="Footer">{links.replace(" aria-current=page", "")}<a href="{GITHUB}">GitHub</a><a href="https://pypi.org/project/ciada/">PyPI</a><a href="https://pronunciada.dev/" data-kin>Pronunciada</a></nav></div>
  <p>Apache-2.0. The speech model is cut down from ZIPA small (CC BY 4.0). The sample recordings are from FLEURS (CC BY 4.0). The English reader was taught from the CMU Pronouncing Dictionary, copyright Carnegie Mellon University.</p>
</footer>
</main>
{COPY}
</body>
</html>
"""
    file = SITE / path / "index.html"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(out, encoding="utf-8")


def install(cls: str = "light") -> str:
    return f'<button class="pill {cls} copy" type="button" data-text="pip install ciada"><code>pip install ciada</code></button>'


LOW, HIGH = 50, 100


def dots() -> str:
    at = lambda v: 100 * (v - LOW) / (HIGH - LOW)

    def row(r, cls=""):
        a, b = r["mfa"], r["ciada"]
        who = esc(r["language"]) + (f"<small>{esc(r['set'])}, {esc(r['what'])}</small>" if "set" in r else "")
        return (f'<div class="dr{cls}"><div class="who">{who}</div><div class="line" role="img" aria-label="MFA {a}%, Ciada {b}%">'
                f'<i class="gap" style="left:{at(a):.2f}%;width:{at(b) - at(a):.2f}%"></i><i class="dot" style="left:{at(a):.2f}%"></i><i class="dot own" style="left:{at(b):.2f}%"></i>'
                f'<span class="v" style="right:calc({100 - at(a):.2f}% + 15px)">{a}</span><span class="v own" style="left:calc({at(b):.2f}% + 15px)">{b}</span></div></div>')

    return f"""<div class="dots">
<div class="key"><span><i class="own"></i>Ciada</span><span><i></i>Montreal Forced Aligner {B["mfa_version"]}</span><span class="what">Word edges within {B["within_ms"]} ms of the reference, %</span></div>
{"".join(row(r) for r in SETS)}
{row({"language": "Average of 10", **AVG}, " avg")}
<p class="note">The axis starts at {LOW}%.</p>
</div>"""


def run(code: str):
    d = json.loads((SITE / f"samples/{code}.json").read_text(encoding="utf-8"))
    return ciada.align(str(SITE / f"samples/{code}.mp3"), d["text"], code), d["text"]


CARD = ("en", "es", "zh", "ru", "de", "ko", "sw", "vi")


def home() -> None:
    a, text = run("de")
    words = json.dumps(a.to_dict()["words"][4], ensure_ascii=False, indent=2)
    words = re.sub(r"\{\s+\"ipa\": (.+?),\s+\"start\": (.+?),\s+\"end\": (.+?)\s+\}", r'{ "ipa": \1, "start": \2, "end": \3 }', words)
    outs = [("Table", "ciada clip.mp3 script.txt de", shown(a)), ("SRT", "-o clip.srt", formats.srt(a)), ("WebVTT", "-o clip.vtt, a time before every word", formats.vtt(a)),
            ("Praat", "-o clip.TextGrid, words and sounds", a.to_textgrid()), ("JSON", "-o clip.json, with margins", words), ("CSV", "-o clip.csv", formats.table(a)), ("Audacity", "-o clip.txt, a label track", formats.labels(a))]
    picks = "".join(f'<button type="button" aria-pressed="{str(i == 0).lower()}">{n}<small>{esc(s)}</small></button>' for i, (n, s, _) in enumerate(outs))
    pres = "".join(f'<pre{"" if i == 0 else " hidden"} tabindex="0">{esc(t.rstrip())}</pre>' for i, (_, _, t) in enumerate(outs))
    tabs = "".join(f'<button type="button" data-code="{c}" aria-pressed="false">{json.loads((SITE / f"samples/{c}.json").read_text(encoding="utf-8"))["name"]}</button>' for c in CARD)
    fast = f"<div><b>{SPEED['ciada']}×</b><span>real time on an Apple M3 Pro laptop’s CPU, many recordings at a time</span></div>"
    ends = {k: v[1] for k, v in NAMES.items()}
    row = "es ar hi zh en bn pt ru ja ur vi tr ko fr de ta te mr th fa sw am ka hy el he my km lo uk pl ha yo zu".split()
    body = f"""
<section class="hero">
<h1>Next-gen forced alignment</h1>
<p class="lead">Ciada is a new forced aligner for general use. Give it a recording and the words that were said, and it tells you when each word and each sound starts and ends. It is one 21 MB package for 102 languages, and it runs offline on an ordinary CPU.</p>
<div class="pills"><a class="pill dark" href="demo/">Try it in your browser</a>{install()}</div>
<div class="clip" style="margin-top:60px">
<div class="tabs" role="group" aria-label="Language of the recording">{tabs}</div>
<div class="lane"></div>
<div class="foot"><button class="play" type="button" aria-label="Play"></button><p>Click a word to hear it alone.</p></div>
<audio preload="none"></audio>
</div>
<div class="figures">
<div><b>10 of 10</b><span>languages where it is more accurate than the Montreal Forced Aligner</span></div>
<div><b>102</b><span>languages read from plain text, no pronunciation dictionary to install</span></div>
<div><b>21<small>MB</small></b><span>for every model file, inside the package</span></div>
{fast}
</div>
</section>

<section>
<div class="intro"><h2>A forced aligner for recordings as they are</h2>
<p>The Montreal Forced Aligner, the usual tool, needs a model and a dictionary for each language, and a script that matches the audio. We built Ciada for the rest: plain text, hour-long recordings, noisy rooms, and scripts that do not quite match.</p></div>
{cards()}
</section>

<section>
<div class="intro"><h2>Closer to the reference than MFA in all 10 languages</h2>
<p>For these ten languages there is an MFA model, and we could get recordings whose word edges were not made with MFA. Both systems got the audio and plain words. Ciada put {AVG["ciada"]}% of word edges within 25 milliseconds of the reference, and MFA {AVG["mfa"]}%. <a href="benchmarks/">See how it was measured</a>.</p></div>
{dots()}
</section>

<section>
<div class="intro"><h2>One command, and the file you need</h2>
<p>Subtitles for a video editor, a TextGrid for Praat, JSON for code. The kind of file is read from its name. Below is what Ciada writes for the German recording above.</p></div>
<div class="outs"><div class="pick" role="group" aria-label="Kind of file">{picks}</div><div>{pres}</div></div>
</section>

<section>
<div class="names"><ul>{"".join(f'<li lang="{c}">{esc(ends[c])}</li>' for c in row)}</ul>
<p>And {len(NAMES) - len(row)} more. A language that is not on the list is read letter by letter. <a href="languages/">All languages, and how far each one has been checked</a>.</p></div>
</section>

<section>
<div class="intro"><h2>What it does not do</h2></div>
<div class="rows">
<div><h3>It does not transcribe</h3><p>Ciada needs the words that were said. If you do not have them, run a speech recognizer first and align what it wrote.</p></div>
<div><h3>Most languages are untested on marks from people</h3><p>Nineteen of the 102 have been compared with word edges that people placed or corrected. For the others we know that the reading fits the audio, not how close the times are.</p></div>
<div><h3>Some scripts need one more package</h3><p>Chinese characters, kanji and Thai word splitting come from optional packages, for example <code>pip install "ciada[zh]"</code>.</p></div>
</div>
</section>

<section>
<a class="built" href="https://pronunciada.dev/"><img src="assets/pronunciada.svg" alt="Pronunciada">
<p>Pronunciada scores pronunciation. It is being rebuilt as an extension of Ciada, so it finds each sound first and then judges it.</p>
<code>"pronunciada"[6:]</code></a>
</section>

<section style="margin-bottom:80px"><div class="end"><h2>Align your first recording</h2><div class="pills">{install()}<a class="pill light" href="docs/">Read the docs</a></div></div></section>
<script type="module">
import {{ gallery }} from "./assets/clip.js";
gallery(document.querySelector(".clip"), "samples/");
const p = [...document.querySelectorAll(".outs .pick button")], t = document.querySelectorAll(".outs pre");
p.forEach((b, i) => b.onclick = () => p.forEach((c, k) => {{ c.setAttribute("aria-pressed", k === i); t[k].hidden = k !== i; }}));
{SCRIPT}
</script>"""
    ld = {"@context": "https://schema.org", "@type": "SoftwareApplication", "name": "Ciada", "url": URL, "applicationCategory": "DeveloperApplication", "operatingSystem": "macOS, Linux, Windows", "softwareVersion": ciada.__version__,
          "description": "Open-source forced aligner for 102 languages.", "license": "https://www.apache.org/licenses/LICENSE-2.0", "downloadUrl": "https://pypi.org/project/ciada/", "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}, "sameAs": [GITHUB]}
    page("", "Ciada: next-gen forced alignment", "Open-source forced aligner. Give it a recording and its text, and it returns when each word and each sound starts and ends. 102 languages, 21 MB, runs on a CPU.", body, f'<script type="application/ld+json">{json.dumps(ld)}</script>\n')


def shown(a) -> str:
    from ciada.__main__ import shown as table

    return table(a)


def demo() -> None:
    samples = "".join(f'<button type="button" data-code="{c}">{n}</button>' for c, n in (("en", "English"), ("es", "Spanish"), ("ru", "Russian"), ("sw", "Swahili")))
    body = f"""
<section style="margin-bottom:96px">
<h1>Try it in your browser</h1>
<p class="lead">This page runs the full Ciada package. The first run downloads about 32 MB. Your recording never leaves this tab.</p>
<div class="samples"><span>Start from an example:</span>{samples}</div>
<div class="panel">
<div class="try">
<div><span class="label">Recording</span><div class="drop"><div><div class="pills"><button class="pill small light" id="pick" type="button">Choose a file</button><button class="pill small light" id="mic" type="button">Record</button></div><div id="what">or drop one here</div></div></div><input id="file" type="file" accept="audio/*,video/mp4" hidden></div>
<div><label for="text">What was said</label><textarea id="text" spellcheck="false" placeholder="The words, as they were spoken"></textarea><label for="lang">Language</label><select id="lang">{"".join(f'<option value="{c}"{" selected" if c == "en" else ""}>{esc(n[0])}</option>' for c, n in sorted(NAMES.items(), key=lambda kv: kv[1][0]) if c not in ("ja", "th", "yue"))}</select></div>
</div>
<div class="go"><button class="pill dark" id="go" type="button" disabled>Align</button><p id="say" role="status">Choose a recording and type what it says.</p></div>
<div class="meter" hidden><i></i></div>
</div>
<div class="result" hidden>
<div class="clip"><div class="lane"></div><div class="foot"><button class="play" type="button" aria-label="Play"></button><p id="note"></p></div><audio></audio></div>
<div class="pills files"></div>
<div class="scroll"><table><thead><tr><th>Word</th><th class="n">Start</th><th class="n">End</th><th class="n">Margin</th><th>Sounds</th></tr></thead><tbody></tbody></table></div>
</div>
<p class="note" style="margin-top:28px">Japanese, Thai and Cantonese need packages that do not run in a browser. They work in the Python version.</p>
</section>
<script type="module" src="demo.js"></script>"""
    page("demo/", "Ciada demo: align a recording in your browser", "Align your own recording with its text in the browser. 99 languages, nothing is uploaded.", body)


def benchmarks() -> None:
    rows = "".join(f'<tr><td>{esc(r["language"])}</td><td>{esc(r["set"])}, {esc(r["what"])}</td><td class="n">{r["ciada"]}</td><td class="n">{r["mfa"]}</td><td class="n">+{r["ciada"] - r["mfa"]:.1f}</td></tr>' for r in SETS)
    fast = f"""<section><div class="intro"><h2>Speed</h2><p>{esc(SPEED["how"])}</p></div>
<div class="scroll"><table><thead><tr><th>System</th><th class="n">Time for {SPEED["minutes"]} minutes of speech</th><th class="n">Times real time</th><th class="n">Peak memory of one process</th></tr></thead><tbody>
{"".join(f'<tr><td>{esc(r["name"])}</td><td class="n">{r["seconds"]} s</td><td class="n">{r["times"]}×</td><td class="n">{r["memory"]}</td></tr>' for r in SPEED["rows"])}</tbody></table></div></section>"""
    q = B["noise"]
    loud = f"""<section><div class="intro"><h2>In noise</h2><p>{esc(q["how"])}</p></div>
<div class="scroll"><table><thead><tr><th>Language</th>{"".join(f'<th class="n">{esc(r["name"])}, Ciada</th><th class="n">MFA</th>' for r in q["rows"])}</tr></thead><tbody>
{"".join(f'<tr><td>{esc(k)}</td>{"".join(f'<td class="n">{v}</td>' for v in vs)}</tr>' for k, vs in q["sets"])}
<tr><td><b>Average of {q["languages"]}</b></td>{"".join(f'<td class="n"><b>{r["ciada"]}</b></td><td class="n"><b>{r["mfa"]}</b></td>' for r in q["rows"])}</tr></tbody></table></div></section>"""
    body = f"""
<section><h1>Benchmarks</h1>
<p class="lead">Ciada against the Montreal Forced Aligner, the usual tool for this job, on recordings whose word edges were marked without either of them.</p>
{dots()}</section>
{loud}
{fast}
<section><div class="intro"><h2>How it was measured</h2></div>
<div class="rows">
<div><h3>The score</h3><p>The share of word starts and ends that land within 25 milliseconds of the reference. The average gives each language the same weight.</p></div>
<div><h3>What each system got</h3><p>The audio and the plain words. Ciada read the words with its own rules. MFA {B["mfa_version"]} used its released model and dictionary for the language, and its own letter-to-sound model for words the dictionary did not have. Dutch has no such model, so there the missing words got Ciada's sounds. MFA was run with two speaker settings and the better one counts.</p></div>
<div><h3>The reference</h3><p>We chose sets that do not name MFA as the source of their marks. Some were marked by hand from the start. Others began with a different automatic aligner and were corrected by hand (Waxholm, IFA, C-COST, Seoul). MARC-Fr was marked by sound, and its word edges are probably derived from those. The maker of Databaker does not say how its marks were made. Their positions fit manual placement. The Dutch spelling rules were corrected on half of the Dutch recordings. On the other half Ciada gets 82.0 and MFA 64.2.</p></div>
<div><h3>What was left out</h3><p>Edges marked within 5 ms of the start or end of a file, for both systems, because many of those are the file's limit rather than a judgment. Clips with a word MFA could not pronounce are left out for both.</p></div>
<div><h3>Weak spots in the sets</h3><p>Mandarin is one speaker in a studio, and Dutch and Portuguese have two speakers each. The marks of two of the four Italian speakers look unreliable, which lowers both systems.</p></div>
<div><h3>A set we do not lead with</h3><p>WildPhonemes has marks that started from MFA and another aligner, so it is not a neutral test of MFA. On its held-out half Ciada scores {B["wildphonemes"]["ciada"]} and MFA {B["wildphonemes"]["mfa"]} over 11 languages. MFA is slightly ahead there in Korean, Russian and Thai, by less than the uncertainty.</p></div>
</div></section>
<section style="margin-bottom:96px"><div class="intro"><h2>All figures</h2></div>
<div class="scroll"><table><thead><tr><th>Language</th><th>Set</th><th class="n">Ciada</th><th class="n">MFA</th><th class="n">Difference</th></tr></thead><tbody>{rows}
<tr><td><b>Average of 10</b></td><td></td><td class="n"><b>{AVG["ciada"]}</b></td><td class="n"><b>{AVG["mfa"]}</b></td><td class="n"><b>+{AVG["ciada"] - AVG["mfa"]:.1f}</b></td></tr></tbody></table></div></section>"""
    page("benchmarks/", "Ciada benchmarks", f"Ciada places {AVG['ciada']}% of word edges within 25 ms of the reference on ten independently marked sets. The Montreal Forced Aligner places {AVG['mfa']}%.", body)


HAND = "ar yue fr el ja ko zh ru es ta th ur vi".split()
HEARD, MARKED = "fa ps sd he".split(), "pt sv de nl it".split()


def languages() -> None:
    def way(c):
        if c == "en":
            return "Small network that learned English spelling", "Yes"
        if c in HAND:
            return "Reader written and tuned by hand", "Yes"
        if c in HEARD:
            return "Letters, with the unwritten vowels picked by the audio", "No"
        return "Table of spelling rules", "Yes" if c in MARKED else "No"

    more = {"zh": "ciada[zh]", "yue": "ciada[yue]", "ja": "ciada[ja]", "th": "ciada[th]"}
    rows = "".join(f'<tr><td>{esc(n[0])}</td><td lang="{c}">{esc(n[1])}</td><td><code>{c}</code></td><td>{way(c)[0]}{f"; needs <code>{more[c]}</code>" if c in more else ""}</td><td>{way(c)[1]}</td></tr>' for c, n in sorted(NAMES.items(), key=lambda kv: kv[1][0]))
    body = f"""
<section><h1>Languages</h1>
<p class="lead">The listening part of Ciada is one model for every language. What differs is how the text is turned into sounds.</p>
<div class="rows">
<div><h3>Checked on edges from people</h3><p>{1 + len(HAND) + len(MARKED)} languages have been compared with word edges that people placed or corrected. The others were read from their spelling rules and compared only with how well the reading fits real recordings.</p></div>
<div><h3>A language that is not here</h3><p>Pass its two- or three-letter code. Each letter is then read the way it is read most often across languages. On field recordings of 7 languages that have no reader and were not in the training data, this put 80.2% of word edges within 25 ms, against 81.0% with the linguists' own phonetic transcription. The letter values were chosen with these recordings in view. It does badly where spelling is far from sound. Scripts other than Latin need <code>pip install "ciada[any]"</code>.</p></div>
<div><h3>Your own sounds</h3><p>If you have the pronunciation of each word in IPA, pass it as <code>sounds=</code> and no reader is used.</p></div>
</div></section>
<section style="margin-bottom:96px"><div class="scroll"><table><thead><tr><th>Language</th><th>Own name</th><th>Code</th><th>How it is read</th><th>Checked on edges from people</th></tr></thead><tbody>{rows}</tbody></table></div></section>"""
    page("languages/", "Languages Ciada can align", "All 102 languages Ciada reads, how each one is read, and which were checked on word edges from people.", body)


def docs() -> None:  # the same text as docs/GUIDE.md: change both
    P = lambda s: f"<pre>{esc(s.strip())}</pre>"
    body = f"""
<section style="margin-bottom:96px"><h1>Docs</h1>
<p class="lead">Python 3.10 or later on macOS, Linux or Windows. The models are inside the package, so nothing is downloaded after the install.</p>
<div class="rows">
<div><h3>Install</h3><div>{P("pip install ciada")}<p>Or run it once without installing, with <a href="https://docs.astral.sh/uv/">uv</a>:</p>{P('uvx ciada clip.wav "what was said" en')}</div></div>
<div><h3>From a terminal</h3><div>{P('''ciada clip.wav "¿Dónde está la biblioteca?" es
ciada talk.mp3 script.txt en -o talk.srt -o talk.TextGrid''')}<p>The text can be written in the command or kept in a file. Without <code>-o</code> a table is printed. File kinds: <code>.srt</code>, <code>.vtt</code>, <code>.TextGrid</code>, <code>.json</code>, <code>.csv</code>, and <code>.txt</code> for Audacity labels. WAV, FLAC, Ogg and MP3 are read directly.</p></div></div>
<div><h3>From Python</h3><div>{P('''import ciada

result = ciada.align("clip.wav", "¿Dónde está la biblioteca?", "es")

for word in result.words:
    print(word.text, word.start, word.end, word.end_margin)
    for sound in word.sounds:
        print("   ", sound.ipa, sound.start, sound.end)

result.save("clip.srt")''')}<p>Times are in seconds. The audio can also be an array of samples with its rate, <code>(samples, 44100)</code>.</p></div></div>
<div><h3>Is the text right?</h3><div>{P('''result = ciada.align("clip.wav", text, "en", check=True)

result.warning                                # set when text and audio do not belong together
[w.text for w in result.words if not w.said]  # words that were never said
result.uncovered                              # speech the text does not have, in long recordings''')}</div></div>
<div><h3>Many recordings</h3><div>{P('''if __name__ == "__main__":
    pairs = ((path, text) for path, text in corpus)          # any number of them
    for result in ciada.align_each(pairs, "en", workers=8):  # an Alignment, or the error of that file
        ...''')}<p>Several run at once, each in a process of its own, and come back in order. <code>align_each</code> hands over each result as soon as it is ready and takes the recordings a few at a time. A file that cannot be read, or that takes its process down, comes back as an error, and the rest carry on. <code>align_many</code> does the same and returns a list at the end.</p></div></div>
<div><h3>While the audio arrives</h3><div>{P('''live = ciada.Live("el gato duerme en la cama", "es")

for chunk in microphone:            # 16 kHz samples, any size
    for word in live.feed(chunk):   # words that are now final
        print(word.text, word.start, word.end)

rest = live.finish()''')}<p>A word is final about 0.6 seconds after it was said. This part is experimental.</p></div></div>
<div><h3>Matching a corpus with tight marks</h3><div>{P('result = ciada.align("clip.wav", text, "en").tightened()')}<p>Some corpora mark a word right where the sound stops, and cut their files at the first and last word. <code>tightened()</code> moves edges beside a pause 10 ms into the word, and takes a first or last word within 0.1 seconds of the file's end to that end.</p></div></div>
<div><h3>Your own pronunciations</h3><div>{P('''ciada.align("clip.wav", "guten Morgen", sounds=[
    ["ɡ", "uː", "t", "ə", "n"],
    ["m", "ɔ", "ɐ", "ɡ", "ə", "n"],
])''')}<p>One list of IPA sounds per word. No reader is used, so any language works.</p></div></div>
<div><h3>Chinese, Japanese, Thai and other scripts</h3><div>{P('''pip install "ciada[zh]"     # Mandarin
pip install "ciada[yue]"    # Cantonese
pip install "ciada[ja]"     # Japanese
pip install "ciada[th]"     # Thai
pip install "ciada[any]"    # languages without a reader, in other scripts
pip install "ciada[all]"    # all of these''')}</div></div>
<div><h3>In a web page</h3><div>{P('''import { load } from "@moglearn/ciada";

const ciada = await load();
const { result, files } = await ciada.align(file, "what was said", "en");''')}<p>This is what the <a href="../demo/">demo</a> runs. The page must be served with the headers <code>Cross-Origin-Opener-Policy: same-origin</code> and <code>Cross-Origin-Embedder-Policy: require-corp</code>.</p></div></div>
<div><h3>Docker</h3><div>{P('docker run --rm -v "$PWD:/work" ghcr.io/moglearn/ciada clip.wav script.txt en -o clip.srt')}</div></div>
</div></section>"""
    page("docs/", "Ciada docs", "Install Ciada and align a recording from a terminal, from Python or in a web page.", body)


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


if __name__ == "__main__":
    for build in (home, demo, benchmarks, languages, docs, missing):
        build()
    if "--wheel" in sys.argv:
        engine(sys.argv[sys.argv.index("--wheel") + 1])
    (SITE / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {URL}sitemap.xml\n")
    (SITE / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">' + "".join(f"<url><loc>{URL}{p}</loc></url>" for p in ["", *(k + "/" for k, _ in PAGES)]) + "</urlset>\n")
    (SITE / "_headers").write_text("/demo/*\n  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n/engine/*\n  Cross-Origin-Embedder-Policy: require-corp\n  Cross-Origin-Resource-Policy: same-origin\n")
    print("site built")
