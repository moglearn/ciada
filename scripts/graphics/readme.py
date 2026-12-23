"""The README images, the social image and the icons.

    python scripts/graphics/readme.py

The waveform and the word edges are the English sample on the site as the package aligned it, and every figure
comes from docs/benchmarks.json.
"""
from __future__ import annotations

import json

import cards
import logo
from common import INK, ROOT, font_css, height_of, render

B = json.loads((ROOT / "docs/benchmarks.json").read_text(encoding="utf-8"))
SETS, AVG, SPEED = sorted(B["sets"], key=lambda r: -r["ciada"]), B["average"], B["speed"]
OUT = ROOT / "docs/assets"
FIELD = (OUT / "gradient.jpg").as_uri()
MINT = "#7df0b8"


def html(body: str, css: str) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{font_css()}*{{box-sizing:border-box;margin:0}}"
            f"body{{font-family:Inter;-webkit-font-smoothing:antialiased;overflow:hidden}}{css}</style></head><body>{body}</body></html>")


def wave(code: str, first: int, last: int, width: float, height: float, step: float = 7, size: int = 23) -> str:
    """Words first..last of a sample as bars, with a line at every edge and the word under it"""
    d = json.loads((ROOT / f"site/samples/{code}.json").read_text(encoding="utf-8"))
    words = d["words"][first:last]
    start, end = words[0]["start"] - 0.06, words[-1]["end"] + 0.06
    x = lambda t: width * (t - start) / (end - start)
    mid, tall, peaks, out = height * 0.42, height * 0.36, d["peaks"], []
    n = int(width / step)
    top = max(peaks)
    for i in range(n):
        a, b = (start + (end - start) * (i + k) / n for k in (0, 1))
        lo, hi = (int(t / d["duration"] * len(peaks)) for t in (a, b))
        v = max(peaks[max(0, lo):max(lo + 1, hi + 1)], default=0) / top
        h = max(2, tall * v ** 0.8)
        out.append(f'<rect x="{i * step:.1f}" y="{mid - h:.1f}" width="{step * 0.42:.1f}" height="{2 * h:.1f}" rx="1.4" fill="#fff" fill-opacity=".9"/>')
    edges = sorted({round(x(w[k]), 1) for w in words for k in ("start", "end")})
    out += [f'<path d="M{e} 0V{height * .97:.0f}" stroke="{MINT}" stroke-opacity=".75" stroke-width="1.5"/>' for e in edges]
    out += [f'<text x="{x((w["start"] + w["end"]) / 2):.1f}" y="{height * .94:.1f}" fill="#fff" font-family="Geist" font-size="{size}" font-weight="500" text-anchor="middle">{w["text"].strip(".,")}</text>' for w in words]
    return f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">{"".join(out)}</svg>'


def cover(name: str, w: int, h: int, pad: int, mark: int, line: int, small: int, art: str, place: str, scale: int = 2, top: bool = False) -> None:
    sign = logo.wordmark("#fff").replace("<svg ", f'<svg height="{mark}" ')
    render(html(f'<div class="c"><div class="t">{sign}<p>Next-gen forced alignment</p><small>102 languages&ensp;·&ensp;21 MB model</small></div><div class="a">{art}</div></div>',
                f".c{{position:relative;width:{w}px;height:{h}px;background:#030e0b url({FIELD}) center/100% 100%;overflow:hidden}}"
                f".t{{position:absolute;left:{pad}px;top:{pad if top else 0}px;height:{'auto' if top else '100%'};display:flex;flex-direction:column;justify-content:center;align-items:flex-start;color:#fff}}"
                f".t svg{{display:block}}p{{font:400 {line}px Geist;letter-spacing:-.02em;margin-top:{line * .95:.0f}px}}small{{font:400 {small}px Geist;color:#b9ecd3;margin-top:{small * .8:.0f}px}}"
                f".a{{position:absolute;{place}}}.a svg{{display:block}}"), OUT / name if "/" not in name else ROOT / name, w, h, scale)


LOW, HIGH = 50, 100


def chart(name: str, w: int, compact: bool) -> None:
    at = lambda v: 100 * (v - LOW) / (HIGH - LOW)
    sign = logo.wordmark("#fff").replace("<svg ", '<svg height="25" ')

    def row(who, what, a, b, cls=""):
        return (f'<div class="r{cls}"><div class="w">{who}<small>{what}</small></div><div class="l"><i class="g" style="left:{at(a):.2f}%;width:{at(b) - at(a):.2f}%"></i>'
                f'<i class="d" style="left:{at(a):.2f}%"></i><i class="d o" style="left:{at(b):.2f}%"></i><b style="right:calc({100 - at(a):.2f}% + 14px);color:#9a9ca0;font-weight:400">{a}</b><b style="left:calc({at(b):.2f}% + 14px)">{b}</b></div></div>')

    rows = "".join(row(r["language"], r["set"] + ", " + r["what"], r["mfa"], r["ciada"]) for r in SETS) + row("Average of 10", "", AVG["mfa"], AVG["ciada"], " avg")
    grid = "grid-template-columns:1fr;gap:8px;padding:12px 0" if compact else "grid-template-columns:310px 1fr;gap:20px;height:49px"
    height = (192 + 11 * 78) if compact else (206 + 11 * 49)
    render(html(f'<div class="c"><h1>{sign}<span>Word edges placed within {B["within_ms"]} ms, %</span></h1><div class="k"><span><i class="o"></i>Ciada</span><span><i></i>Montreal Forced Aligner {B["mfa_version"]}</span></div>{rows}<p>The axis starts at {LOW}%. Audio and plain words given to both.</p></div>',
                f".c{{width:{w}px;height:{height}px;padding:42px 44px;background:{INK};color:#fff}}h1{{display:flex;flex-wrap:wrap;align-items:center;gap:12px 14px;font:400 23px Geist;color:#a2a4a8;letter-spacing:-.01em}}"
                ".k{display:flex;flex-wrap:wrap;gap:8px 26px;margin:20px 0 18px;font-size:15px;color:#a2a4a8}.k span{display:flex;align-items:center;gap:9px}.k i{width:11px;height:11px;border-radius:9px;background:#77797d}.k i.o{background:%s}" % MINT +
                f".r{{display:grid;{grid};align-items:center;border-top:1px solid #202224}}.w{{font-size:16.5px;display:flex;align-items:baseline;gap:10px;white-space:nowrap}}.w small{{font-size:12.5px;color:#85878b}}"
                ".l{position:relative;height:24px}.l:before{content:'';position:absolute;left:0;right:0;top:12px;border-top:1px solid #26282b}.l i{position:absolute;top:12px}.d{width:13px;height:13px;margin:-6px 0 0 -6px;border-radius:9px;background:#77797d;box-shadow:0 0 0 3px %s}.d.o{background:%s}.g{height:3px;margin-top:-1px;background:linear-gradient(90deg,#77797d,%s)}" % (INK, MINT, MINT) +
                f".l b{{position:absolute;top:2px;font:500 15.5px/20px Geist Mono;background:{INK};padding:0 3px}}.avg .w{{font-weight:600}}p{{font:400 13px Geist Mono;color:#7b7d81;margin-top:18px}}"), OUT / name, w, height)


def figures(name: str, w: int, h: int, columns: int) -> None:
    cells = [("10 of 10", "languages more accurate than<br>the Montreal Forced Aligner"), ("102", "languages read from<br>plain text")]
    cells.append((f'{SPEED["ciada"]}<em>×</em>', "real time on an<br>Apple M3 Pro CPU") if SPEED else ("21<em>MB</em>", "for every model file,<br>inside the package"))
    render(html('<div class="c">' + "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in cells) + "</div>",
                f".c{{width:{w}px;height:{h}px;padding:0 48px;display:grid;grid-template-columns:repeat({columns},auto);justify-content:{'space-between' if columns > 1 else 'start'};align-content:space-evenly;align-items:center;color:#fff;background:#030e0b url({FIELD}) center/cover}}"
                "b{display:block;font:300 62px/1 Geist;letter-spacing:-.045em}em{font:300 28px Geist;margin-left:6px;letter-spacing:0}span{display:block;margin-top:14px;font-size:16px;line-height:1.4;color:#d4efe2}"), OUT / name, w, h)


def abilities(w: int, compact: bool) -> None:
    """The cards of the home page as two pictures"""
    css = (ROOT / "site/assets/site.css").read_text(encoding="utf-8").replace("url(gradient.jpg)", f"url({FIELD})") + "body{background:transparent;line-height:30px}.reading{grid-template-columns:1fr}.reading .play{display:none}"
    if compact:
        css += ".cards{grid-template-columns:1fr}.wave.slim{display:block}.deep .wave:not(.slim){display:none}.card,.card.wide{padding:34px 32px}.card.wide h3{font-size:36px;line-height:40px}.noise{grid-template-columns:1fr;gap:24px}"
    end, (hour, rest) = "-compact" if compact else "", cards.pictures()
    for name, body, more in ((f"hour{end}.jpg", hour, "body{background:#04110c}.card.deep{border-radius:0}"), (f"abilities{end}.png", f'<div class="cards">{rest}</div>', ".cards{padding:2px 2px 8px}")):
        page = html(f"<title>0</title>{body}", "").replace("</style>", css + more + "</style>")
        render(page, OUT / name, w, height_of(page, w), transparent=name.endswith("png"))


if __name__ == "__main__":
    abilities(1000, False)
    abilities(520, True)
    cover("cover.jpg", 1200, 390, 60, 74, 36, 26, wave("en", 0, 4, 560, 250), "right:52px;top:74px")
    cover("cover-compact.jpg", 760, 520, 48, 62, 33, 25, wave("en", 0, 4, 664, 190, size=25), "left:48px;bottom:30px", top=True)
    cover("site/assets/social.jpg", 1200, 630, 72, 92, 44, 31, wave("en", 0, 4, 1056, 220, size=27), "left:72px;bottom:44px", 1, True)
    chart("chart-mfa.png", 1000, False)
    chart("chart-mfa-compact.png", 620, True)
    figures("figures.jpg", 1000, 200, 3)
    figures("figures-compact.jpg", 620, 500, 1)
    for size, file in ((192, "icon-192.png"), (180, "apple-touch-icon.png")):
        render(f"<body style='margin:0'>{logo.tile('#fff').replace('<svg ', f'<svg width={size} height={size} style=display:block ').replace('rx=', 'data-r=')}</body>", ROOT / "site/assets" / file, size, size, 1)
