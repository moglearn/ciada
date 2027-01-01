"""The README images, the social image and the icons.

    python scripts/graphics/readme.py

The pictures are the ones on the home page (cards.py), in black on yellow and white, and every figure comes from
docs/benchmarks.json. The hero is an SVG with its letters as outlines.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import cards
import logo
from common import ROOT, font_css, height_of, render

B = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))
SETS, AVG, SPEED = sorted(B["sets"], key=lambda r: -r["ciada"]), B["average"], B["speed"]
OUT = ROOT / "docs/assets"
SUN = "#ffd60a"
TITLE = "Pretty good forced alignment"


def html(body: str, css: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>0</title><style>{font_css()}*{{box-sizing:border-box;margin:0}}"
            f"body{{font-family:Inter;-webkit-font-smoothing:antialiased;overflow:hidden}}svg{{display:block}}{css}</style></head><body>{body}</body></html>")


def line(text: str, x: float, y: float, size: float, weight: float = 400, tracking: float = 0.0, end: bool = False) -> str:
    """One line of Geist as outlines, from x to the right or (end) ending at x"""
    paths, width, upem = logo.outline(text, weight, tracking)
    k = size / upem
    return f'<g transform="translate({x - (width * k if end else 0):.1f} {y:.1f}) scale({k:.5f})">{paths}</g>'


def poster(w: int, h: int, body: str, label: str, round_: int = 28) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{label}"><clipPath id="c"><rect width="{w}" height="{h}" rx="{round_}"/></clipPath>'
            f'<g clip-path="url(#c)"><rect width="{w}" height="{h}" fill="{SUN}"/>{body}</g></svg>\n')


def figures() -> list[tuple[str, str]]:
    fewer = round(100 * (AVG["ciada"] - AVG["mfa"]) / (100 - AVG["mfa"]))
    return [(f"{fewer}%", "fewer errors than MFA"), (f'{SPEED["ciada"]}×', "real time on laptop"), ("1,000+", "languages"), (f"{cards.FILES[0][1]} MB", "for all languages")]


def span(text: str, size: float, weight: float = 400, tracking: float = 0.0) -> float:
    """How wide a line of Geist is"""
    _, width, upem = logo.outline(text, weight, tracking)
    return width * size / upem


def sign(x: float, y: float, tall: float) -> str:
    art = logo.wordmark("#000")
    _, _, vw, vh = map(float, art.split('viewBox="')[1].split('"')[0].split())
    return art.replace("<svg ", f'<svg x="{x}" y="{y}" width="{tall * vw / vh:.1f}" height="{tall}" ')


def award(x: float, y: float, w: float) -> str:
    """The laurel of the home page, w wide, with its top left corner at x, y"""
    k = w / 211
    z = k * 118 / 102

    def middle(text: str, base: float, size: float, weight: float = 400, tracking: float = 0.0) -> str:
        _, wide, upem = logo.outline(text, weight, tracking)
        return line(text, x + w / 2 - wide * size * k / upem / 2, y + base * k, size * k, weight, tracking)

    half = lambda at, flip: f'<g color="#000" transform="translate({at:.1f} {y + z:.1f}) scale({flip * z:.4f} {z:.4f})">{logo.branch()}</g>'
    return half(x - 2.6 * z, 1) + half(x + w + 2.6 * z, -1) + middle("#1", 55, 52, 400, .01) + middle("FA-Bench", 84, 17.5, 500, -.015) + middle("Dec 31, 2026", 103.5, 12.4)


def title(rows: tuple, pad: float, top: float, size: float, lead: float = 0) -> str:
    return "".join(line(t, pad - size * (.05 if t[0] == "f" else .075), top + i * lead, size, 400, -.05) for i, t in enumerate(rows))


def reach(word: str, wide: float, size: float, gap: float) -> tuple[list, list]:
    """The outermost points of a word in Geist, left and right, measured from its middle and from the flat side of its half circle"""
    w, tall, low, tail = wide / 2, gap + .735 * size, gap + .54 * size, gap + .92 * size      # of a d, an x, and a g that hangs down
    return {"Pretty": ([(-w, gap + .72 * size)], [(w - .24 * size, gap + .66 * size), (w, low)]), "good": ([(-w + .05 * size, tail), (-w, tall)], [(w, tall)]),
            "forced": ([(-w + .1 * size, tall), (-w, low)], [(w, tall)]), "alignment": ([(-w, tall)], [(w, tall)])}[word]


WEIGHT, TIGHT = 500, -.045


def halves(words: list[str], w: float, size: float, margin: float, off: float, air: float, gaps: tuple) -> tuple[list, float]:
    """One line of the title: for each word the smallest half circle that leaves `air` around its letters. The first and the last run `off` the canvas, and their words begin and end at the margin.
    -> [(word, its left edge from the middle of the half circle, radius, over the line?, gap to the line)], the room that is left"""
    out = []
    for i, word in enumerate(words):
        wide, up = span(word, size, WEIGHT, TIGHT), i % 2 == 0
        points, radius = sum(reach(word, wide, size, gaps[not up]), []), wide / 2
        while True:
            push = 0 if 0 < i < len(words) - 1 else (margin + wide / 2 + off - radius) * (1 if i == 0 else -1)      # the word is not in the middle of a half circle that runs off
            if all((x + push) ** 2 + y * y <= (radius - air) ** 2 for x, y in points):
                break
            radius += .25
        out.append((word, push - wide / 2, radius, up, gaps[not up]))
    return out, w + 2 * off - sum(2 * r for _, _, r, _, _ in out)


def title_wave(words: list[str], w: float, size: float, margin: float, off: float, air: float, gaps: tuple):
    """-> how far the line reaches up and down, and a function that draws it at a height"""
    row, room = halves(words, w, size, margin, off, air, gaps)
    row = [(t, left, r + room / 2 / len(row), up, gap) for t, left, r, up, gap in row]

    def draw(y: float) -> str:
        out, x = "", -off
        for i, (word, left, r, up, gap) in enumerate(row):
            wide = span(word, size, WEIGHT, TIGHT)
            at = margin if i == 0 else w - margin - wide if i == len(row) - 1 else x + r - wide / 2
            out += f'<path d="M{x:.2f} {y}a{r:.2f} {r:.2f} 0 0 {int(up)} {2 * r:.2f} 0z"/><g fill="{SUN}">{line(word, at, y - gap if up else y + gap + .735 * size, size, WEIGHT, TIGHT)}</g>'
            x += 2 * r
        return out

    return max(r for _, _, r, up, _ in row if up), max(r for _, _, r, up, _ in row if not up), draw


def largest(lines: list[list[str]], w: float, *rest) -> float:
    size = 40
    while all(halves(words, w, size + .5, *rest)[1] >= 0 for words in lines):
        size += .5
    return size


def hero(name: str, slim: bool = False) -> None:
    """The title as the mark: each word in its own half circle, over and under one line, the ends running off the canvas. Two lines on a phone"""
    words = TITLE.split()
    if slim:
        w, margin, rest = 620, 40, (40, 44, 7, (14, 12))
        size = largest([words[:2], words[2:]], w, *rest)
        (up, down, first), (up2, down2, second) = (title_wave(part, w, size, *rest) for part in (words[:2], words[2:]))
        y = 108 + up
        y2 = y + max(up2, down) + 16
        h, body = round(y2 + down2 + 40), sign(margin, 36, 44) + first(round(y)) + second(round(y2))
    else:
        w, margin, rest = 1200, 64, (64, 74, 11, (18, 15))
        size = largest([words], w, *rest)
        up, down, draw = title_wave(words, w, size, *rest)
        y = round(54 + up)
        h = round(y + down + 54)
        body = draw(y) + sign(margin, h - 104, 54)
    (OUT / name).write_text(poster(w, h, body, f"Ciada. {TITLE}."), encoding="utf-8")


def strip(name: str, slim: bool = False) -> None:
    """The rank and the four figures, in a narrow box under the hero, with the same room between all of them"""
    rank, when, body = "#1", "FA-Bench, Dec 31, 2026", ""

    def laurel(x: float, y: float, tall: float, size: float) -> str:
        z, wide = tall / 102, tall * 1.78
        half = lambda at, flip: f'<g color="#000" transform="translate({at:.1f} {y:.1f}) scale({flip * z:.4f} {z:.4f})">{logo.branch()}</g>'
        return half(x - 2.6 * z, 1) + half(x + wide + 2.6 * z, -1) + line(rank, x + wide / 2 - span(rank, size, 400, .01) / 2, y + tall / 2 + size * .36, size, 400, .01)

    if slim:
        w, h, pad, big, small = 620, 440, 40, 56, 22
        body = laurel(pad, 40, 92, 62) + line("on FA-Bench", pad + 196, 80, 30, 500, -.015) + line("Dec 31, 2026", pad + 197, 116, small)
        for i, (a, b) in enumerate(figures()):
            x, y = pad + i % 2 * 284, 226 + i // 2 * 126
            body += line(a, x - big * .04, y, big, 400, -.045) + line(b, x, y + 38, small)
    else:
        w, h, pad, big, small = 1200, 176, 64, 50, 19
        wide = [span(when, small)] + [max(span(a, big, 400, -.045), span(b, small)) for a, b in figures()]
        gap, x = (w - 2 * pad - sum(wide)) / (len(wide) - 1), pad
        body = laurel(x, 30, 66, 46) + line(when, x, 128, small)
        for (a, b), before in zip(figures(), wide):
            x += before + gap
            body += line(a, x - big * .04, 86, big, 400, -.045) + line(b, x, 128, small)
    label = f"{rank} on {when}. " + " ".join(f"{a} {b}." for a, b in figures())
    (OUT / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{label}"><rect x=".75" y=".75" width="{w - 1.5}" height="{h - 1.5}" rx="28" fill="#fff" stroke="#dedcd3" stroke-width="1.5"/>{body}</svg>\n', encoding="utf-8")


def card(name: str) -> None:
    """The picture other sites show with a link to ciada.dev: the title, the laurel as wide as a figure below it, and four figures"""
    w, h, pad, gap, size, lead, top, big, small, y = 1200, 630, 64, 32, 112, 110, 256, 54, 21.5, 462
    cell = (w - 2 * pad - 3 * gap) / 4
    body = sign(pad, pad - 2, 38) + title(("Pretty good", "forced alignment"), pad, top, size, lead) + award(w - pad - cell, top + lead / 2 - size * .36 - 68, cell)
    for i, (a, b) in enumerate(figures()):
        x = pad + i * (cell + gap)
        body += f'<rect x="{x:.1f}" y="{y}" width="{cell:.1f}" height="1.25"/>' + line(a, x - big * .04, y + big * 1.3, big, 400, -.045) + line(b, x, y + big * 1.3 + small * 1.85, small)
    render(html(poster(w, h, body, f"Ciada. {TITLE}.", 0), ""), ROOT / name, w, h, 1)


LOW, HIGH = 50, 100
CARD = "border-radius:28px;background:#fff;border:1px solid #dedcd3"
GAP = 24                                  # between two boxes, as wide as the gap GitHub leaves under a picture


def edge(w: int) -> int:
    """Every text starts where the title of the hero does"""
    return 54 if w > 800 else 40


def head(w: int) -> str:
    big, small = (34, 18) if w > 800 else (37, 21)
    return (f"h2{{font:400 {big}px/1.18 Geist;letter-spacing:-.04em;max-width:none;margin:0 0 8px;color:#000}}"
            f".c>p{{margin:0;font:400 {small}px/1.45 Inter;color:#56585a;max-width:none}}")


def chart(name: str, w: int) -> None:
    at = lambda v: 100 * (v - LOW) / (HIGH - LOW)
    slim = w < 800

    def row(who, a, b):
        return (f'<div class="r"><div class="w">{who}</div><div class="l"><i class="g" style="left:{at(a):.2f}%;width:{at(b) - at(a):.2f}%"></i>'
                f'<i class="d" style="left:{at(a):.2f}%"></i><i class="d o" style="left:{at(b):.2f}%"></i><b class="m" style="right:calc({100 - at(a):.2f}% + 16px)">{a}</b><b style="left:calc({at(b):.2f}% + 16px)">{b}</b></div></div>')

    rows = "".join(row(r["language"], r["mfa"], r["ciada"]) for r in SETS)
    grid = "grid-template-columns:1fr;gap:2px;padding:9px 0" if slim else "grid-template-columns:260px 1fr;gap:20px;height:42px"
    page = html(f'<div class="c"><h2>Ahead in all ten languages</h2><p>Word edges within {B["within_ms"]} ms. The axis starts at {LOW}%.</p>'
                f'<div class="k"><div><b>{AVG["ciada"]}%</b><i class="o"></i>Ciada</div><div><b>{AVG["mfa"]}%</b><i></i>Montreal Forced Aligner</div></div>{rows}</div>',
                f"body{{background:none}}.c{{width:{w}px;padding:{edge(w) - 4}px {edge(w)}px {edge(w) - 8}px;{CARD};color:#000}}{head(w)}"
                f".k{{display:grid;grid-template-columns:1fr 1fr;gap:{28 if slim else 32}px;margin:36px 0 {22 if slim else 30}px}}.k div{{border-top:1px solid #000;padding-top:18px;font:400 {21 if slim else 18}px/1.5 Inter;letter-spacing:{-.02 if slim else 0}em;white-space:nowrap}}"
                ".k b{display:block;font:400 48px/52px Geist;letter-spacing:-.045em;margin:0 0 6px -.04em}.k i{display:inline-block;width:12px;height:12px;border-radius:6px;background:#a5a39b;margin-right:9px}.k i.o{background:#000}"
                f".r{{display:grid;{grid};align-items:center}}.w{{font:400 {21 if slim else 19}px/28px Inter}}.l b{{font-size:{21 if slim else 18}px!important}}"
                ".l{position:relative;height:28px}.l i{position:absolute;top:14px}.d{width:14px;height:14px;margin:-7px 0 0 -7px;border-radius:7px;background:#a5a39b}.d.o{background:#000}.g{height:6px;margin-top:-3px;background:%s}" % SUN +
                ".l b{position:absolute;top:1px;font:500 18px/26px Inter;font-variant-numeric:tabular-nums}.l b.m{font-weight:400;color:#56585a}")
    render(page, OUT / name, w, height_of(page, w), transparent=True)


def sheet(body: str, extra: str) -> str:
    """Pictures of the home page with its own styles"""
    return html(body, "").replace("</style>", (ROOT / "site/assets/site.css").read_text(encoding="utf-8") + "body{background:none;line-height:30px}" + extra + "</style>")


def noise(name: str, w: int) -> None:
    clean, talk, _ = B["noise"]["rows"]
    slim = w < 800
    page = sheet(f'<div class="c"><h2>Resilient to noise</h2><p>With people talking in the background, MFA loses {clean["mfa"] - talk["mfa"]:.0f} points. Ciada loses {clean["ciada"] - talk["ciada"]:.0f}.</p>{cards.slope(slim, 440)}</div>',
                 f".c{{width:{w}px;padding:{edge(w) - 4}px {edge(w)}px {edge(w) - 10}px;{CARD}}}{head(w)}.slope{{margin:34px 0 0 {-12 if slim else -7}px}}"
                 ".slope .ln{stroke-width:2.5}.slope .ln.own{stroke-width:7}.slope text{font-size:23px}.slope .v.own{font-size:33px;font-weight:400}.slope .nm{font-size:21px}.slope .nm.own{font-weight:500}"
                 ".slim{display:block!important}.slope.slim text{font-size:15px}.slope.slim .v.own{font-size:23px}.slope.slim .ln{stroke-width:2}.slope.slim .ln.own{stroke-width:5}")
    render(page, OUT / name, w, height_of(page, w), transparent=True)


def two(w: int) -> str:
    """Two boxes side by side, or one under the other"""
    wide = w > 800
    return (f"display:grid;width:{w}px;gap:{GAP}px;grid-template-columns:{'repeat(2,minmax(0,1fr))' if wide else 'minmax(0,1fr)'}", f"padding:{48 if wide else 34}px {54 if wide else 34}px {48 if wide else 38}px")


def light(name: str, w: int) -> None:
    """Speed and size, the same five aligners, as bars"""
    grid, pad = two(w)
    page = sheet('<div class="two"><div class="c"><h2>Fast, without a GPU</h2><p>Times real time on an Apple M3 Pro. Ciada ran several recordings at once.</p>' + cards.speed() + "</div>"
                 '<div class="c"><h2>One small model</h2><p>Size of the models. MFA and WhisperX need another one for each language.</p>' + cards.files() + "</div></div>",
                 f".two{{{grid}}}.c{{{pad};{CARD}}}{head(w)}.c h2{{font-size:30px;line-height:36px;white-space:nowrap}}.c>p{{font-size:{16 if w > 800 else 18}px;line-height:25px}}"
                 ".rates{gap:16px;margin-top:32px}.rates p{margin:0 0 7px;font-size:17px;line-height:30px;white-space:nowrap}.rates b{font-size:28px;line-height:30px}.rates i{height:8px}")
    render(page, OUT / name, w, height_of(page, w), transparent=True)


FILL = """<script>
document.querySelectorAll(".w").forEach((box) => {                       // rows as even as they can be, in the same order
  const all = [...box.children], wide = all.map((e) => e.getBoundingClientRect().width + 22), n = all.length;
  const room = box.clientWidth + 22;
  let rows = Math.ceil(wide.reduce((a, b) => a + b) / room) - 1, best;
  do {
    rows += 1;
    best = Array.from({ length: rows + 1 }, () => Array(n + 1).fill([Infinity, 0]));
    best[0][0] = [0, 0];
    for (let r = 1; r <= rows; r++) for (let j = 1; j <= n; j++) for (let i = j - 1, sum = 0; i >= 0; i--) {
      sum += wide[i];
      if (sum > room) break;
      const cost = best[r - 1][i][0] + (room - sum) ** 2;
      if (cost < best[r][j][0]) best[r][j] = [cost, i];
    }
  } while (best[rows][n][0] === Infinity);
  const cut = [n];
  for (let r = rows; r; r--) cut.unshift(best[r][cut[0]][1]);
  box.replaceChildren(...cut.slice(1).map((end, k) => { const p = document.createElement("p"); p.append(...all.slice(cut[k], end)); return p; }));
});
</script>"""


def wall(name: str, w: int, size: int, head: int, pad: int) -> None:
    """The 102 languages with spelling rules, each by its own name, around the headline"""
    names = [n[1] for n in json.loads((ROOT / "docs/languages.json").read_text(encoding="utf-8")).values()]
    row = lambda part: '<div class="w">' + "".join(f"<bdi>{n}</bdi>" for n in part) + "</div>"
    page = html(f'<div class="c">{row(names[:51])}<h2>1,000+ languages</h2>{row(names[51:])}</div>' + FILL,
                f"body{{background:none}}.c{{width:{w}px;padding:{pad}px;background:{SUN};border-radius:28px}}h2{{font:400 {head}px/1 Geist;letter-spacing:-.058em;text-align:center;margin:{round(head * .34)}px 0 {round(head * .42)}px;white-space:nowrap}}"
                f".w{{font:400 {size}px/{round(size * 1.62)}px Geist,'Noto Sans',sans-serif}}.w p{{display:flex;justify-content:space-between}}bdi{{white-space:nowrap}}")
    render(page, OUT / name, w, height_of(page, w), transparent=True)


def features(name: str, w: int) -> None:
    """The four cards of the home page"""
    grid, pad = two(w)
    page = sheet(f'<div class="two{" wide" if w > 800 else ""}">' + "".join(f'<div class="c"><h2>{title}</h2><p>{text}</p><div class="art">{art()}</div></div>' for _, title, text, art in cards.CARDS) + "</div>",
                 f".two{{{grid}}}.c{{{pad};{CARD}}}{head(w)}.c h2{{font-size:30px;line-height:36px;white-space:nowrap}}.c>p{{font-size:{16 if w > 800 else 18}px;line-height:25px;min-height:50px}}"
                 ".art{padding-top:34px}.huge,.said{font-size:38px!important;line-height:54px!important;letter-spacing:-.04em}.huge .dim{font-size:32px;line-height:54px}.said{margin:0}.play,.said li+li{display:none}"
                 ".huge del{text-decoration-thickness:2px}.wide .huge:has(del){max-width:270px}.sure i{height:22px}.sure i::after{width:2px;margin-left:-1px}.sure small{font-size:18px}")
    render(page, OUT / name, w, height_of(page, w), transparent=True)


def pair(name: str, w: int, ratio: float) -> None:
    """Pronunciada over Ciada, with the mark as the line between them (the same panel is on the site)"""
    h, r = round(w / ratio), w / 6
    sky = (ROOT / "site/assets/pronunciada-field.jpg").as_uri()
    line = f"M0 0H{w}V{h / 2}A{r} {r} 0 0 0 {4 * r} {h / 2}A{r} {r} 0 0 1 {2 * r} {h / 2}A{r} {r} 0 0 0 0 {h / 2}z"
    tall = lambda svg: svg.replace("<svg ", f'<svg height="{28 if ratio > 2 else 32}" ')
    up = "left:50%;top:44px;transform:translateX(-50%);text-align:center;justify-items:center" if ratio > 2 else "left:40px;top:38px"
    render(html(f'<div class="c"><i></i><div class="up">{tall(logo.wordmark("#fff", "Pronunciada", logo.pronunciada))}<p>scores how well<br>each sound was said</p></div>'
                f'<div class="lo">{tall(logo.wordmark("#000"))}<p>finds when<br>each sound was said</p></div></div>',
                f"body{{background:none}}.c{{position:relative;width:{w}px;height:{h}px;background:{SUN};border-radius:28px;overflow:hidden}}i{{position:absolute;inset:0;background:#0d1444 url({sky}) center/cover;clip-path:path('{line}')}}"
                f".c div{{position:absolute;display:grid;gap:12px;white-space:nowrap}}p{{font:400 {20 if ratio > 2 else 24}px/{26 if ratio > 2 else 31}px Geist;letter-spacing:-.01em}}.up{{{up};color:#fff}}.lo{{left:{54 if ratio > 2 else 40}px;bottom:{44 if ratio > 2 else 38}px;color:#000}}"), OUT / name, w, h, transparent=True)


def icon(size: int, file: str) -> None:
    render(f"<body style='margin:0'>{logo.tile().replace('<svg ', f'<svg width={size} height={size} style=display:block ').replace('rx=', 'data-r=')}</body>", ROOT / "site/assets" / file, size, size, 1)


if __name__ == "__main__":
    jobs = [
        (hero, "title-wave.svg", False), (hero, "title-wave-compact.svg", True), (strip, "figures.svg", False), (strip, "figures-compact.svg", True),
        (card, "site/assets/preview-laurel.jpg"),
        (chart, "accuracy.png", 1000), (chart, "accuracy-compact.png", 620),
        (noise, "resilience.png", 1000), (noise, "resilience-compact.png", 620),
        (wall, "names.png", 1000, 20, 76, 54), (wall, "names-compact.png", 620, 22, 58, 40),
        (light, "speed-15.png", 1000), (light, "speed-15-compact.png", 520),
        (features, "abilities.png", 1000), (features, "abilities-compact.png", 520),
        (pair, "pair.png", 1000, 2.4), (pair, "pair-compact.png", 620, 1.1),
        (icon, 192, "icon-192.png"), (icon, 180, "apple-touch-icon.png"),
    ]
    with ThreadPoolExecutor(3) as pool:
        for done in [pool.submit(f, *a) for f, *a in jobs]:
            done.result()
