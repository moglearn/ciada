"""The Ciada logo as outlines: site/assets/logo-light.svg and favicon.svg, and Pronunciada's name for the links to it.

    python scripts/graphics/logo.py

The mark is three half circles along one line: a sound wave, and also two eyes and a smile.
The lettering is Geist.
"""
from __future__ import annotations

import math

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen

from common import ROOT, fonts

WEIGHT, TRACKING, MARK, TILE = 560, -0.022, 0.54, 0.26  # TILE: the mark's height as a part of an icon's side
BOX = 1.0  # height of Pronunciada's mark, and of the drawing around either name


def outline(text: str, weight: float = WEIGHT, tracking: float = TRACKING):
    """-> (paths, width, units per em), with the baseline at y = 0 and y pointing down"""
    face = hb.Face(hb.Blob.from_file_path(str(fonts() / "Geist.ttf")))
    font = hb.Font(face)
    font.set_variations({"wght": weight})
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {"kern": True, "liga": False})
    x, parts = 0.0, []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        pen = SVGPathPen(None)
        font.draw_glyph_with_pen(info.codepoint, pen)
        if pen.getCommands():
            parts.append(f'<path transform="translate({x:.1f} 0) scale(1 -1)" d="{pen.getCommands()}"/>')
        x += pos.x_advance + tracking * face.upem
    return "".join(parts), x - tracking * face.upem, face.upem


def mark(height: float, color: str) -> tuple[str, float]:
    """The mark centered on y = 0 with its left edge at x = 0 -> (svg, width). It is three times as wide as it is tall."""
    d, r = height, height / 2
    half = lambda x, over: f"M{x:.2f} 0a{r:.2f} {r:.2f} 0 0 {over} {d:.2f} 0z"
    return f'<path d="{half(0, 1)}{half(d, 0)}{half(2 * d, 1)}" fill="{color}"/>', 3 * d


def pronunciada(height: float, color: str) -> tuple[str, float]:
    """Pronunciada's mark: three squares that touch at the corners"""
    s = height / 3
    d = "".join(f"M{x * s:.2f} {(y - 1.5) * s:.2f}h{s:.2f}v{s:.2f}h{-s:.2f}z" for x, y in ((0, 0), (1, 1), (0, 2)))
    return f'<path d="{d}" fill="{color}"/>', 2 * s


def wordmark(color: str, name: str = "Ciada", draw=mark) -> str:
    paths, width, upem = outline(name)
    cap = 0.72 * upem
    top = cap / 2 + (BOX / 2 + 0.015) * upem
    bottom = top - cap
    sign, w = draw((MARK if draw is mark else BOX) * upem, color)
    shift = w + 0.27 * upem
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {-top:.0f} {width + shift:.0f} {top + bottom:.0f}" role="img" aria-label="{name}">'
            f'<g transform="translate(0 {-cap / 2:.0f})">{sign}</g><g fill="{color}" transform="translate({shift:.0f} 0)">{paths}</g></svg>\n')


def branch(pairs: int = 8) -> str:
    """The left branch of a laurel wreath, about 54 by 102 units: a stem, leaves in pairs at even steps along it, and one at the tip"""
    at = lambda d: (46 - 31 * math.sin(math.radians(d)), 50 + 46 * math.cos(math.radians(d)))
    steps = [22 + 144 * i / 400 for i in range(401)]
    run = [0.0]
    for a, b in zip(steps, steps[1:]):
        run.append(run[-1] + math.dist(at(a), at(b)))

    def leaf(degrees: float, turn: float, a: float, b: float, off: float = 1.3) -> str:
        (x, y), (u, v) = at(degrees), at(degrees + .5)
        way = math.atan2(v - y, u - x) + math.radians(turn)
        return (f'<path transform="translate({x + off * math.cos(way):.2f} {y + off * math.sin(way):.2f}) rotate({math.degrees(way):.1f})" '
                f'd="M0 0C{a * .16:.1f} {-b * 1.1:.1f} {a * .58:.1f} {-b * 1.25:.1f} {a:.1f} 0C{a * .62:.1f} {b:.1f} {a * .22:.1f} {b * 1.05:.1f} 0 0z"/>')

    out = ['<path fill="none" stroke="currentColor" stroke-width=".8" stroke-linecap="round" d="M' + "L".join("{:.1f} {:.1f}".format(*at(d)) for d in range(6, 167, 5)) + '"/>']
    for i in range(pairs + 1):
        t = i / pairs
        degrees = steps[min(range(401), key=lambda n: abs(run[n] - run[-1] * t))]
        k = .78 + .32 * math.sin(math.pi * (t * .9 + .12)) - .22 * t        # the leaves are largest a third of the way up
        out += [leaf(degrees, 0, 16.3 * k, 3.5 * k, 0)] if i == pairs else [leaf(degrees, -36, 15.5 * k, 3.5 * k), leaf(degrees, 38, 12.5 * k, 3.1 * k)]
    return "".join(out)


def tile(background: str | None = "#ffd60a", color: str = "#000", size: int = 100) -> str:
    sign, w = mark(TILE * size, color)
    back = f'<rect width="{size}" height="{size}" rx="{0.24 * size:.0f}" fill="{background}"/>' if background else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" role="img" aria-label="Ciada">{back}'
            f'<g transform="translate({(size - w) / 2:.1f} {size / 2})">{sign}</g></svg>\n')


if __name__ == "__main__":
    (ROOT / "site/assets/logo-light.svg").write_text(wordmark("#000"), encoding="utf-8")
    (ROOT / "site/assets/favicon.svg").write_text(tile(), encoding="utf-8")
