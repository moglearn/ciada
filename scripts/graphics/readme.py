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
TITLE = "Ridiculously good forced alignment"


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


def hero(name: str, slim: bool = False, card: bool = False) -> None:
    """The name, the title and the four figures; card: the picture other sites show with a link"""
    fewer = round(100 * (AVG["ciada"] - AVG["mfa"]) / (100 - AVG["mfa"]))
    cells = [(f"{fewer}%", "fewer misplaced", "word edges than MFA"), (f'{SPEED["ciada"]}×', "real time on", "a laptop CPU"),
             ("1,000+", "languages,", "102 built in"), (f"{cards.FILES[0][1]} MB", "one model for", "every language")]
    if slim:
        w, h, pad, tall, size, top = 620, 690, 38, 36, 78, 190
        spots, big, small = [(pad, 414), (334, 414), (pad, 582), (334, 582)], 60, 24
    else:
        w, h, pad, tall, size, top = 1200, 654, 60, 42, 124, 262
        spots, big, small = [(pad, 530), (384, 530), (672, 530), (972, 530)], 66, 24
    if card:
        h, pad, top, spots = 630, 56, 250, [(x, 512) for x, _ in spots]
    sign = logo.wordmark("#000")
    _, _, vw, vh = map(float, sign.split('viewBox="')[1].split('"')[0].split())
    body = sign.replace("<svg ", f'<svg x="{pad}" y="{pad}" width="{tall * vw / vh:.1f}" height="{tall}" ')
    body += line(TITLE.split(" forced")[0], pad - size * .05, top, size, 400, -.055) + line("forced alignment", pad - size * .02, top + size * .95, size, 400, -.055)
    for (x, at), (a, b, c) in zip(spots, cells):
        body += line(a, x - big * .04, at, big, 500, -.05) + line(b, x, at + small * 1.7, small, 400) + line(c, x, at + small * 3, small, 400)
    art = poster(w, h, body, f"Ciada. {TITLE}. " + " ".join(f"{a} {b} {c}." for a, b, c in cells), 0 if card else 28)
    if card:
        return render(html(art, ""), ROOT / name, w, h, 1)
    (OUT / name).write_text(art, encoding="utf-8")


LOW, HIGH = 50, 100
CARD = "border-radius:28px;background:#fff;border:1px solid #dedcd3"


def chart(name: str, w: int, compact: bool) -> None:
    at = lambda v: 100 * (v - LOW) / (HIGH - LOW)

    def row(who, a, b, cls=""):
        return (f'<div class="r{cls}"><div class="w">{who}</div><div class="l"><i class="g" style="left:{at(a):.2f}%;width:{at(b) - at(a):.2f}%"></i>'
                f'<i class="d" style="left:{at(a):.2f}%"></i><i class="d o" style="left:{at(b):.2f}%"></i><b class="m" style="right:calc({100 - at(a):.2f}% + 18px)">{a}</b><b style="left:calc({at(b):.2f}% + 18px)">{b}</b></div></div>')

    rows = "".join(row(r["language"], r["mfa"], r["ciada"]) for r in SETS)
    grid = "grid-template-columns:1fr;gap:4px;padding:12px 0" if compact else "grid-template-columns:250px 1fr;gap:20px;height:46px"
    page = html(f'<div class="c"><h1>Ahead in all ten languages</h1><div class="k"><p><b>{AVG["ciada"]}%</b><i class="o"></i>Ciada</p><p class="m"><b>{AVG["mfa"]}%</b><i></i>Montreal Forced Aligner</p></div><p class="s">Word edges within {B["within_ms"]} ms, average and by language</p>{rows}<p class="n">The axis starts at {LOW}%.</p></div>',
                f"body{{background:none;padding-bottom:8px}}.c{{width:{w}px;padding:44px 44px 34px;{CARD};color:#000}}h1{{font:400 {38 if compact else 44}px/1.05 Geist;letter-spacing:-.045em}}"
                ".k{display:flex;flex-wrap:wrap;gap:20px %dpx;margin:26px 0 0}.k p{font-size:21px;line-height:30px}.k b{display:block;font:400 %dpx/1 Geist;letter-spacing:-.055em;margin:0 0 10px -.03em}.k .m b{color:#8d8b83}.k i{display:inline-block;width:15px;height:15px;border-radius:9px;background:#a5a39b;margin-right:10px}.k i.o{background:#000}.s{margin:26px 0 18px;padding-top:18px;border-top:1px solid #dedcd3}" % ((56, 84) if compact else (110, 116)) +
                f".r{{display:grid;{grid};align-items:center}}.w{{font-size:21px}}"
                ".l{position:relative;height:28px}.l i{position:absolute;top:14px}.d{width:18px;height:18px;margin:-9px 0 0 -9px;border-radius:9px;background:#a5a39b}.d.o{background:#000}.g{height:10px;margin-top:-5px;background:%s}" % SUN +
                ".l b{position:absolute;top:1px;font:600 20px/26px Inter;font-variant-numeric:tabular-nums}.l b.m{font-weight:400;color:#56585a}.s,.n{font-size:17px;line-height:24px;color:#56585a}.n{padding-top:14px}")
    render(page, OUT / name, w, height_of(page, w), transparent=True)


def sheet(body: str, extra: str) -> str:
    """Pictures of the home page with its own styles"""
    return html(body, "").replace("</style>", (ROOT / "site/assets/site.css").read_text(encoding="utf-8") + "body{background:none;line-height:30px;padding-bottom:2px}" + extra + "</style>")


def noise(name: str, w: int) -> None:
    clean, talk, _ = B["noise"]["rows"]
    slim = w < 800
    page = sheet(f'<div class="c"><h2>Resilient to noise</h2><p>With people talking in the background, MFA loses {clean["mfa"] - talk["mfa"]:.0f} points. Ciada loses {clean["ciada"] - talk["ciada"]:.0f}.</p>{cards.slope(slim, 460)}</div>',
                 f".c{{width:{w}px;padding:44px;{CARD}}}.c h2{{font:400 {38 if slim else 44}px/1.05 Geist;letter-spacing:-.045em;max-width:none;margin:0 0 12px}}.c>p{{margin:0 0 36px;font-size:21px;line-height:30px;color:#56585a}}"
                 ".slope .ln{stroke-width:4}.slope .ln.own{stroke-width:10}.slope text{font-size:25px}.slope .v.own{font-size:40px}.slope .nm{font-size:22px}.slim{display:block!important}.slope.slim text{font-size:16px}.slope.slim .v.own{font-size:26px}")
    render(page, OUT / name, w, height_of(page, w), transparent=True)


def light(name: str, w: int) -> None:
    """Speed and size, the same five aligners, as bars"""
    wide = w > 800
    page = sheet(f'<div class="two"><div class="c"><h2>Fast, without a GPU</h2><p>Times real time on an Apple M3 Pro. Ciada ran several recordings at once.</p>{cards.speed()}</div>'
                 f'<div class="c"><h2>One small model</h2><p>Size of the models. MFA and WhisperX need another one for each language.</p>{cards.files()}</div></div>',
                 f".two{{width:{w}px;display:grid;grid-template-columns:{'repeat(2,minmax(0,1fr))' if wide else 'minmax(0,1fr)'};gap:20px}}.c{{padding:36px 34px;{CARD};display:flex;flex-direction:column}}"
                 ".c h2{font:400 34px/38px Geist;letter-spacing:-.045em;max-width:none;margin:0 0 12px;white-space:nowrap}.c>p{margin:0 0 32px;font-size:18px;line-height:26px;color:#26292a}.c>ul{margin-top:auto}"
                 ".rates{gap:15px}.rates p{margin:0 0 6px;font-size:18px;line-height:32px;white-space:nowrap}.rates b{font-size:32px;line-height:32px}.rates i{height:14px}")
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
    two = w > 800
    page = sheet('<div class="cards">' + "".join(cards.card(*c) for c in cards.CARDS) + "</div>",
                 f".cards{{width:{w}px;padding:2px 2px 4px;grid-template-columns:{'repeat(2,minmax(0,1fr))' if two else 'minmax(0,1fr)'}}}.card{{padding:34px 34px 38px}}.card{{box-shadow:0 0 0 1px #dedcd3}}.card h3{{font-size:34px;line-height:38px;letter-spacing:-.045em;margin:0 0 12px;white-space:nowrap}}.card p{{font-size:18px;line-height:26px}}"
                 ".card>.art{padding-top:48px}.huge{font-size:56px;line-height:72px}.play,.said li+li{display:none}.huge .dim,.said{font-size:40px;line-height:72px}.said{margin:0}.sure small{font-size:22px}")
    render(page, OUT / name, w, height_of(page, w), transparent=True)


def pair(name: str, w: int, ratio: float) -> None:
    """Pronunciada over Ciada, with the mark as the line between them (the same panel is on the site)"""
    h, r = round(w / ratio), w / 6
    sky = (ROOT / "site/assets/pronunciada-field.jpg").as_uri()
    line = f"M0 0H{w}V{h / 2}A{r} {r} 0 0 0 {4 * r} {h / 2}A{r} {r} 0 0 1 {2 * r} {h / 2}A{r} {r} 0 0 0 0 {h / 2}z"
    tall = lambda svg: svg.replace("<svg ", '<svg height="34" ')
    up = "left:50%;top:40px;transform:translateX(-50%);text-align:center;justify-items:center" if ratio > 2 else "left:34px;top:32px"
    render(html(f'<div class="c"><i></i><div class="up">{tall(logo.wordmark("#fff", "Pronunciada", logo.pronunciada))}<p>scores how well<br>each sound was said</p></div>'
                f'<div class="lo">{tall(logo.wordmark("#000"))}<p>finds when<br>each sound was said</p></div></div>',
                f"body{{background:none}}.c{{position:relative;width:{w}px;height:{h}px;background:{SUN};border-radius:28px;overflow:hidden}}i{{position:absolute;inset:0;background:#0d1444 url({sky}) center/cover;clip-path:path('{line}')}}"
                f".c div{{position:absolute;display:grid;gap:14px;white-space:nowrap}}p{{font:300 25px/31px Geist;letter-spacing:-.02em}}.up{{{up};color:#fff}}.lo{{left:{40 if ratio > 2 else 34}px;bottom:32px;color:#000}}"), OUT / name, w, h, transparent=True)


def icon(size: int, file: str) -> None:
    render(f"<body style='margin:0'>{logo.tile().replace('<svg ', f'<svg width={size} height={size} style=display:block ').replace('rx=', 'data-r=')}</body>", ROOT / "site/assets" / file, size, size, 1)


if __name__ == "__main__":
    jobs = [
        (hero, "hero.svg", False), (hero, "hero-compact.svg", True),
        (hero, "site/assets/card.jpg", False, True),
        (chart, "edges.png", 1000, False), (chart, "edges-compact.png", 620, True),
        (noise, "noise.png", 1000), (noise, "noise-compact.png", 620),
        (wall, "languages.png", 1000, 23, 112, 44), (wall, "languages-compact.png", 620, 23, 70, 36),
        (light, "light.png", 1000), (light, "light-compact.png", 520),
        (features, "features.png", 1000), (features, "features-compact.png", 520),
        (pair, "together.png", 1000, 2.4), (pair, "together-compact.png", 620, 1.1),
        (icon, 192, "icon-192.png"), (icon, 180, "apple-touch-icon.png"),
    ]
    with ThreadPoolExecutor(3) as pool:
        for done in [pool.submit(f, *a) for f, *a in jobs]:
            done.result()
