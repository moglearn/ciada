"""The Ciada logo as outlines: logo-light.svg, logo-dark.svg, logo-mark.svg, favicon.svg.

    python scripts/graphics/logo.py

The mark is Pronunciada's, unchanged: three squares that touch at the corners, the middle one stepped out to the right.
The lettering is Geist.
"""
from __future__ import annotations

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen

from common import ROOT, fonts

WEIGHT, TRACKING, MARK, TILE = 560, -0.022, 1.05, 0.62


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
    """The mark centered on y = 0 with its left edge at x = 0 -> (svg, width)"""
    s = height / 3
    squares = "".join(f"M{x * s:.2f} {(y - 1.5) * s:.2f}h{s:.2f}v{s:.2f}h{-s:.2f}z" for x, y in ((0, 0), (1, 1), (0, 2)))
    return f'<path d="{squares}" fill="{color}"/>', 2 * s


def wordmark(color: str) -> str:
    paths, width, upem = outline("Ciada")
    cap = 0.72 * upem
    top = cap / 2 + (MARK / 2 + 0.015) * upem
    bottom = top - cap
    sign, w = mark(MARK * upem, color)
    shift = w + 0.27 * upem
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {-top:.0f} {width + shift:.0f} {top + bottom:.0f}" role="img" aria-label="Ciada">'
            f'<g transform="translate(0 {-cap / 2:.0f})">{sign}</g><g fill="{color}" transform="translate({shift:.0f} 0)">{paths}</g></svg>\n')


def tile(background: str | None = "#fff", color: str = "#000", size: int = 100) -> str:
    sign, w = mark(TILE * size, color)
    back = f'<rect width="{size}" height="{size}" rx="{0.24 * size:.0f}" fill="{background}"/>' if background else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" role="img" aria-label="Ciada">{back}'
            f'<g transform="translate({(size - w) / 2:.1f} {size / 2})">{sign}</g></svg>\n')


if __name__ == "__main__":
    for folder in (ROOT / "docs/assets", ROOT / "site/assets"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "logo-light.svg").write_text(wordmark("#000"), encoding="utf-8")
        (folder / "logo-dark.svg").write_text(wordmark("#fff"), encoding="utf-8")
    from kin import name
    (ROOT / "docs/assets/pronunciada-light.svg").write_text(name("#9aa39f", "#0c8a5a"), encoding="utf-8")
    (ROOT / "docs/assets/pronunciada-dark.svg").write_text(name("#77807c", "#7df0b8"), encoding="utf-8")
    (ROOT / "site/assets/pronunciada.svg").write_text(name("#aab5af", "#000"), encoding="utf-8")
    (ROOT / "docs/assets/logo-mark.svg").write_text(tile(None), encoding="utf-8")
    (ROOT / "site/assets/favicon.svg").write_text(tile(), encoding="utf-8")
