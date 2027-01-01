"""The README images, the social image and the icons.

    python scripts/graphics/readme.py

The pictures are the ones on the home page (cards.py), in black on yellow and white, and every figure comes from
docs/benchmarks.json. The hero is an SVG with its letters as outlines.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

import cards
import logo
from common import ROOT, font_css, height_of, render

B = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))
SETS, AVG = sorted(B["sets"], key=lambda r: -r["ciada"]), B["average"]
OUT = ROOT / "docs/assets"
SUN = "#ffd60a"
TITLE = "Pretty good forced alignment"
ROWS = ("Pretty good", "forced alignment")


def html(body: str, css: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>0</title><style>{font_css()}*{{box-sizing:border-box;margin:0}}"
            f"body{{font-family:Inter;-webkit-font-smoothing:antialiased;overflow:hidden}}svg{{display:block}}{css}</style></head><body>{body}</body></html>")


def line(text: str, x: float, y: float, size: float, weight: float = 400, tracking: float = 0.0, end: bool = False) -> str:
    """One line of Geist as outlines, from x to the right or (end) ending at x"""
    paths, width, upem = logo.outline(text, weight, tracking)
    k = size / upem
    return f'<g transform="translate({x - (width * k if end else 0):.1f} {y:.1f}) scale({k:.5f})">{paths}</g>'


def flush(text: str, x: float, y: float, size: float, weight: float = 400, tracking: float = 0.0) -> str:
    """The same, with the ink of the first letter exactly at x: a 1 and an f have more empty room before them than an l"""
    paths, _, upem = logo.outline(text, weight, tracking)
    d = re.search(r' d="([^"]+)"', paths).group(1)
    left = min(float(v) for command, numbers in re.findall(r"([MLHQC])([^MLHVQCTZ]*)", d) for v in re.findall(r"-?\d*\.?\d+(?:e-?\d+)?", numbers)[:: 1 if command == "H" else 2])
    return line(text, x - left * size / upem, y, size, weight, tracking)


def poster(w: int, h: int, body: str, label: str, round_: int = 28) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{label}"><clipPath id="c"><rect width="{w}" height="{h}" rx="{round_}"/></clipPath>'
            f'<g clip-path="url(#c)"><rect width="{w}" height="{h}" fill="{SUN}"/>{body}</g></svg>\n')


def figures() -> list[tuple[str, str]]:
    fewer = round(100 * (AVG["ciada"] - AVG["mfa"]) / (100 - AVG["mfa"]))
    return [("1,000+", "languages"), ("0", "dictionaries needed"), (f"{fewer}%", "fewer errors than MFA"), (f"{cards.FILES[0][1]} MB", "for all languages")]


def span(text: str, size: float, weight: float = 400, tracking: float = 0.0) -> float:
    """How wide a line of Geist is"""
    _, width, upem = logo.outline(text, weight, tracking)
    return width * size / upem


def sign(x: float, y: float, tall: float) -> str:
    art = logo.wordmark("#000")
    _, _, vw, vh = map(float, art.split('viewBox="')[1].split('"')[0].split())
    return art.replace("<svg ", f'<svg x="{x}" y="{y}" width="{tall * vw / vh:.1f}" height="{tall}" ')


def award(x: float, y: float, w: float, date: float = 12.4) -> str:
    """The laurel of the home page, w wide, with its top left corner at x, y"""
    k = w / 211
    z = k * 118 / 102

    def middle(text: str, base: float, size: float, weight: float = 400, tracking: float = 0.0) -> str:
        _, wide, upem = logo.outline(text, weight, tracking)
        return line(text, x + w / 2 - wide * size * k / upem / 2, y + base * k, size * k, weight, tracking)

    half = lambda at, flip: f'<g color="#000" transform="translate({at:.1f} {y + z:.1f}) scale({flip * z:.4f} {z:.4f})">{logo.branch()}</g>'
    return half(x - 3.9 * z, 1) + half(x + w + 3.9 * z, -1) + middle("#1", 55, 52, 400, .01) + middle("FA-Bench", 84, 17.5, 500, -.015) + middle("Dec 31, 2026", 103.5 + (date - 12.4) * .6, date)


def title(rows: tuple, pad: float, top: float, size: float, lead: float = 0) -> str:
    return "".join(flush(t, pad, top + i * lead, size, 400, -.05) for i, t in enumerate(rows))


def cover(w: int, h: int, top: float, y: float, size: float = 112, date: float = 12.4, round_: int = 28) -> str:
    """The hero of the home page: the name, the title with the laurel beside it, as wide as the last column, and the four figures under lines"""
    pad, gap, lead, big, small = 64, 32, size * .982, 54, 21.5
    cell = (w - 2 * pad - 3 * gap) / 4
    body = sign(pad, pad - 2, 38) + title(ROWS, pad, top, size, lead) + award(w - pad - cell, top + lead / 2 - size * .36 - 68, cell, date)
    for i, (a, b) in enumerate(figures()):
        x = pad + i * (cell + gap)
        body += f'<rect x="{x:.1f}" y="{y}" width="{cell:.1f}" height="1.25"/>' + flush(a, x, y + big * 1.3, big, 400, -.045) + flush(b, x, y + big * 1.3 + small * 1.85, small)
    return poster(w, h, body, label(), round_)


def label() -> str:
    return f"Ciada. {TITLE}. #1 on FA-Bench, Dec 31, 2026. " + " ".join(f"{a} {b}." for a, b in figures())


def slim_cover() -> str:
    """The same for a phone: the rank in a row of its own, so that its words stay large enough to read"""
    w, pad, gap, size, big, small, tall = 620, 40, 28, 68, 56, 23, 92
    cell, z, wide = (w - 2 * pad - gap) / 2, tall / 102, tall * 1.78
    body = sign(pad, 38, 42) + title(ROWS, pad, 180, size, 68)
    half = lambda at, flip: f'<g color="#000" transform="translate({at:.1f} 314) scale({flip * z:.4f} {z:.4f})">{logo.branch()}</g>'
    body += half(pad - 3.9 * z, 1) + half(pad + wide + 3.9 * z, -1) + line("#1", pad + wide / 2 - span("#1", 62, 400, .01) / 2, 382, 62, 400, .01)
    body += flush("on FA-Bench", pad + 198, 354, 31, 500, -.015) + flush("Dec 31, 2026", pad + 198, 391, small)
    for i, (a, b) in enumerate(figures()):
        x, y = pad + i % 2 * (cell + gap), 446 + i // 2 * 156
        body += f'<rect x="{x:.1f}" y="{y}" width="{cell:.1f}" height="2"/>' + flush(a, x, y + 72, big, 400, -.045) + flush(b, x, y + 111, small)
    return poster(w, 758, body, label())


def hero(name: str, slim: bool = False) -> None:
    (OUT / name).write_text(slim_cover() if slim else cover(1200, 587, 222, 406, 92, 14), encoding="utf-8")


def card(name: str) -> None:
    """The picture other sites show with a link to ciada.dev"""
    render(html(cover(1200, 630, 248, 454, 100, 14, 0), ""), ROOT / name, 1200, 630, 1)


LOW, HIGH = 50, 100
CARD = "border-radius:28px;background:#fff;border:1px solid #dedcd3"
GAP = 24                                  # between two boxes, as wide as the gap GitHub leaves under a picture


NIGHT = """
.c{background:#161b22!important;border-color:#2d343d!important;color:#f0f3f6!important}
h2,.k,.w,.l b,.rates b,.rates li:first-child p,.huge{color:#f0f3f6!important}
.c>p,.l b.m,.rates p,.huge .dim,.said li,.sure small{color:#9aa4b0!important}
.k div{border-color:#77818d!important}.k i,.d,.rates li:not(:first-child) i{background:#737d89!important}.k i.o,.d.o,.sure i::after{background:#fff!important}
.slope .up{stroke:#2d343d!important}.slope .ln:not(.own){stroke:#737d89!important}.slope .pt:not(.own){fill:#737d89!important}
.slope text{fill:#9aa4b0!important}.slope .v.own,.slope .nm.own{fill:#f0f3f6!important}.slope .pt.own{fill:#fff!important}
.huge mark,.huge del{color:#000!important}
"""


def draw(page: str, name: str, w: int) -> None:
    """A picture of white boxes, or of dark ones for GitHub's dark themes when the name says so"""
    if "-dark" in name:
        page = page.replace("</style>", NIGHT + "</style>", 1)
    render(page, OUT / name, w, height_of(page, w), transparent=True)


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
    draw(page, name, w)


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
    draw(page, name, w)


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
    draw(page, name, w)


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
    draw(page, name, w)


def addon(name: str, w: int) -> None:
    """Ciada, and Pronunciada as the 20 MB that are added to it"""
    wide, sky = w > 800, (ROOT / "site/assets/pronunciada-field.jpg").as_uri()
    pad, tall, big, small, box = (64, 38, 64, 21.5, 320) if wide else (40, 42, 66, 25, 262)
    side = (w - GAP) / 2 if wide else w
    h = box if wide else 2 * box + GAP
    sized = lambda svg: svg.replace("<svg ", f'<svg height="{tall}" ')
    cell = lambda kind, mark_, size, text: f'<div class="{kind}">{sized(mark_)}<b>{size}</b><span>{text}</span></div>'
    render(html('<div class="t"><i></i>' + cell("y", logo.wordmark("#000"), f"{cards.FILES[0][1]} MB", "finds when each sound was said")
                + cell("b", logo.wordmark("#fff", "Pronunciada", logo.pronunciada), "20 MB", "scores how well each sound was said") + "</div>",
                f"body{{background:none}}.t{{position:relative;display:grid;gap:{GAP}px;width:{w}px;height:{h}px;grid-template-columns:{'1fr 1fr' if wide else '1fr'}}}.t>div{{position:relative;height:{box}px;border-radius:28px;overflow:hidden}}"
                f".y{{background:{SUN};color:#000}}.b{{color:#fff;background:#0d1444 url({sky}) 60% center/cover}}.t svg,.t b,.t span{{position:absolute;left:{pad}px}}.t svg{{top:{pad - 10}px;width:auto}}"
                f".t b{{bottom:{pad + small * 1.3 + 12:.0f}px;font:400 {big}px/1 Geist;letter-spacing:-.045em;margin-left:-3px}}.t span{{bottom:{pad - 8}px;font:400 {small}px/1.3 Geist;white-space:nowrap}}"
                f".t i{{position:absolute;z-index:1;left:{side + GAP / 2 - 28 if wide else w / 2 - 28:.0f}px;top:{h / 2 - 28:.0f}px;width:56px;height:56px;border-radius:50%;background:#fff}}"
                ".t i::before,.t i::after{content:'';position:absolute;left:17px;top:27px;width:22px;height:2px;background:#000}.t i::after{transform:rotate(90deg)}"), OUT / name, w, h, transparent=True)


def icon(size: int, file: str) -> None:
    render(f"<body style='margin:0'>{logo.tile().replace('<svg ', f'<svg width={size} height={size} style=display:block ').replace('rx=', 'data-r=')}</body>", ROOT / "site/assets" / file, size, size, 1)


BOXES = [(chart, "accuracy.png", 1000), (chart, "accuracy-compact.png", 620), (noise, "resilience.png", 1000), (noise, "resilience-compact.png", 620),
         (light, "speed-15.png", 1000), (light, "speed-15-compact.png", 520), (features, "abilities.png", 1000), (features, "abilities-compact.png", 520)]

if __name__ == "__main__":
    jobs = [
        (hero, "cover-even.svg", False), (hero, "cover-even-compact.svg", True),
        (card, "site/assets/preview-even.jpg"),
        (wall, "names.png", 1000, 20, 76, 54), (wall, "names-compact.png", 620, 22, 58, 40),
        *((f, n.replace(".png", "-dark.png"), w) for f, n, w in BOXES), *BOXES,
        (addon, "addon.png", 1200), (addon, "addon-compact.png", 620),
        (icon, 192, "icon-192.png"), (icon, 180, "apple-touch-icon.png"),
    ]
    with ThreadPoolExecutor(3) as pool:
        for done in [pool.submit(f, *a) for f, *a in jobs]:
            done.result()
