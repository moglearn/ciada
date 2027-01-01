"""The moving picture at the top of the README: real recordings, and each word lit for as long as Ciada says it lasts.

    python scripts/graphics/heard.py

One SVG with its letters as outlines. It runs at the speed of the recordings (site/samples), and the word times are the
ones in the same folder. A still version is for people who have asked their computer for less motion. Needs ffmpeg.
"""
from __future__ import annotations

import array
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

from common import ROOT, fonts

OUT = ROOT / "docs/assets"
SUN = "#ffd60a"
LANGUAGES = ("en", "zh", "es", "ru")
HAN = (Path("/System/Library/Fonts/Hiragino Sans GB.ttc"), 0)      # only the outlines of the letters shown are used
BEFORE, AFTER, FADE = .35, 1.25, .25                               # seconds of rest around each recording
ROOM = .1                                                          # seconds of sound shown before the first and after the last word
DAY = {"card": "#fff", "edge": "#dedcd3", "ink": "#000", "dim": "#b9b7ae", "note": "#77756d"}
NIGHT = {"card": "#161b22", "edge": "#2d343d", "ink": "#f0f3f6", "dim": "#57616d", "note": "#9aa4b0"}


@lru_cache(None)
def font(han: bool):
    face = hb.Face(hb.Blob.from_file_path(str(HAN[0] if han else fonts() / "Geist.ttf")), HAN[1] if han else 0)
    f = hb.Font(face)
    if not han:
        f.set_variations({"wght": 400})
    return f, face.upem


@lru_cache(None)
def letters(text: str, size: float, tracking: float) -> tuple[str, float]:
    """One line as a path with its baseline at 0 -> (path, width)"""
    han = any("\u3000" <= c <= "\u9fff" for c in text)
    f, upem = font(han)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(f, buf, {"kern": True, "liga": False})
    k, x, out = size / upem, 0.0, []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        if not info.codepoint:
            raise SystemExit(f"no letter for {text}")
        pen = SVGPathPen(None, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        f.draw_glyph_with_pen(info.codepoint, TransformPen(pen, (k, 0, 0, -k, x, 0)))
        out.append(pen.getCommands())
        x += pos.x_advance * k + tracking * size
    return "".join(out), x - tracking * size


def sound(code: str, start: float, end: float, n: int) -> list[float]:
    raw = array.array("h", subprocess.run(["ffmpeg", "-v", "error", "-i", str(ROOT / f"site/samples/{code}.mp3"), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                                          capture_output=True, check=True).stdout)
    step = (end - start) * 16000 / n
    peak = [max((abs(v) for v in raw[int(start * 16000 + i * step):int(start * 16000 + (i + 1) * step)]), default=0) for i in range(n)]
    return [(p / max(peak)) ** .8 for p in peak]


def scene(code: str, at: float, total: float, c: dict, g: dict, still: int | None) -> tuple[str, float]:
    """One recording, from `at` seconds on -> (drawing, seconds it takes)"""
    data = json.loads((ROOT / f"site/samples/{code}.json").read_text(encoding="utf-8"))
    words, w, pad = data["words"], g["w"] - 2 * g["pad"], g["pad"]
    a, b = words[0]["start"] - ROOM, words[-1]["end"] + ROOM
    length = BEFORE + (b - a) + AFTER
    x = lambda t: pad + (t - a) / (b - a) * w
    when = lambda t: (at + BEFORE + t - a) / total
    han = code == "zh"
    size, tracking = (g["han"], .02) if han else (g["size"], -.04)
    gap = 0 if han else letters("a a", size, tracking)[1] - 2 * letters("a", size, tracking)[1]

    wide = [letters(word["text"], size, tracking)[1] for word in words]
    gap += size * tracking if han else 0

    def broken(room: float) -> list:
        rows, row, used = [], [], 0.0
        for i, this in enumerate(wide):
            if row and used + this > room:
                rows.append(row)
                row, used = [], 0.0
            row.append((i, used, this))
            used += this + gap
        return rows + [row]

    rows = broken(w)
    rows = next(r for room in range(round(max(wide)) + 1, round(w) + 9, 8) if len(r := broken(min(room, w))) == len(rows))     # lines of about the same length
    lead = size * (1.36 if not han else 1.45)
    first = g["text"] + (g["lines"] - len(rows)) * g["size"] * 1.36 / 2 + (size - g["size"]) * .3
    spot = {i: (pad + left, first + r * lead, this) for r, line in enumerate(rows) for i, left, this in line}

    n = round(w / g["bar"])
    step, mid, tall = w / n, g["wave"], g["tall"]
    path = "".join(f"M{pad + (i + .5) * step:.1f} {mid - max(1, v * tall / 2):.1f}v{max(2, v * tall):.1f}" for i, v in enumerate(sound(code, a, b, n)))
    stroke = f'fill="none" stroke-width="{g["bar"] * .5:.2f}" stroke-linecap="round"'
    wave = lambda color, clip="": f'<use href="#w{code}" stroke="{color}"{clip}/>'
    show = lambda on, off: f'<animate attributeName="opacity" dur="{total:.2f}s" repeatCount="indefinite" calcMode="discrete" values="0;1;0" keyTimes="0;{on:.5f};{off:.5f}"/>'
    end = (at + length) / total

    defs = f'<path id="w{code}" d="{path}" {stroke}/>'
    body = ""
    if g["name"]:
        body += f'<path transform="translate({pad} {g["name"]})" d="{letters(data["name"], g["note"], -.01)[0]}" fill="{c["note"]}"/>'
    plain = "".join(f'<path id="{code}{i}" transform="translate({px:.1f} {py:.1f})" d="{letters(words[i]["text"], size, tracking)[0]}"/>' for i, (px, py, _) in spot.items())
    body += f'<g fill="{c["dim"]}">{plain}</g>' + wave(c["dim"])

    # what has been said so far
    if still is None:
        defs += (f'<clipPath id="p{code}"><rect y="{mid - tall:.0f}" height="{2 * tall}" x="{pad}" width="0"><animate attributeName="width" dur="{total:.2f}s" repeatCount="indefinite" '
                 f'values="0;0;{w};{w}" keyTimes="0;{when(a):.5f};{when(b):.5f};1"/></rect></clipPath>')
    else:
        defs += f'<clipPath id="p{code}"><rect y="{mid - tall:.0f}" height="{2 * tall}" x="{pad}" width="{x(words[still]["end"]) - pad:.1f}"/></clipPath>'
    body += wave(c["ink"], f' clip-path="url(#p{code})"')
    body += f'<g fill="{c["ink"]}">' + "".join(
        f'<use href="#{code}{i}">{show(when(word["start"]), end) if still is None else ""}</use>' for i, word in enumerate(words) if still is None or i <= still) + "</g>"

    # the word being said, in the sentence and in the sound
    for i, word in enumerate(words):
        if still is not None and i != still:
            continue
        px, py, across = spot[i]
        side, l, r = size * (.13 if not han else .03), x(word["start"]), x(word["end"])
        top, high = py - size * (.95 if not han else 1.02), size * (1.3 if not han else 1.28)
        box_top, box = mid - tall / 2 - g["air"], tall + 2 * g["air"]
        from_, to = letters(f'{word["start"]:.2f}', g["note"], -.01), letters(f'{word["end"]:.2f}', g["note"], -.01)
        roomy = r - l > from_[1] + to[1] + 14
        cx = (l + r) / 2
        under = box_top + box + g["note"] * 1.5
        both = letters(f'{word["start"]:.2f} – {word["end"]:.2f}', g["note"], -.01)
        label = (f'<path transform="translate({l:.1f} {under:.1f})" d="{from_[0]}"/><path transform="translate({r - to[1]:.1f} {under:.1f})" d="{to[0]}"/>' if roomy else
                 f'<path transform="translate({min(max(cx - both[1] / 2, pad), pad + w - both[1]):.1f} {under:.1f})" d="{both[0]}"/>')
        defs += f'<clipPath id="c{code}{i}"><rect x="{l:.1f}" y="{box_top:.1f}" width="{r - l:.1f}" height="{box}"/></clipPath>'
        body += (f'<g{"" if still is not None else " opacity=\"0\""}>{show(when(word["start"]), when(word["end"])) if still is None else ""}'
                 f'<g fill="{SUN}"><rect x="{px - side:.1f}" y="{top:.1f}" width="{across + 2 * side:.1f}" height="{high:.1f}" rx="{g["round"]}"/>'
                 f'<rect x="{l:.1f}" y="{box_top:.1f}" width="{r - l:.1f}" height="{box}" rx="{g["round"]}"/></g>'
                 f'<use href="#{code}{i}" fill="#000"/>{wave("#000", f" clip-path=\"url(#c{code}{i})\"")}<g fill="{c["ink"]}">{label}</g></g>')
    if still is None:
        s, f = at / total, FADE / total
        values, times = ("0;1;1;0;0", (0, f, end - f, end, 1)) if at == 0 else ("0;0;1;1;0;0", (0, s - 1e-5, s + f, end - f, end, 1))
        if at and end > 1 - 1e-6:
            values, times = "0;0;1;1;0", (0, s - 1e-5, s + f, 1 - f, 1)
        body = f'<animate attributeName="opacity" dur="{total:.2f}s" repeatCount="indefinite" values="{values}" keyTimes="{";".join(f"{t:.5f}" for t in times)}"/>' + body
        body = f'<g opacity="{1 if at == 0 else 0}">{body}</g>'
    return f"<defs>{defs}</defs>{body}", length


WIDE = {"w": 1000, "h": 420, "pad": 54, "size": 46, "han": 54.5, "lines": 2, "text": 130, "name": 62, "note": 18, "wave": 288, "tall": 112, "bar": 4, "air": 10, "round": 8}
SLIM = {"w": 620, "h": 520, "pad": 40, "size": 42, "han": 58, "lines": 3, "text": 138, "name": 64, "note": 23, "wave": 380, "tall": 112, "bar": 5, "air": 10, "round": 8}


def picture(name: str, g: dict, c: dict, still: int | None = None, only: tuple = LANGUAGES) -> Path:
    total = sum(scene(code, 0, 1, c, g, None)[1] for code in only)
    at, body = 0.0, ""
    for code in only if still is None else only[:1]:
        art, length = scene(code, at, total, c, g, still)
        body, at = body + art, at + length
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{g["w"]}" height="{g["h"]}" viewBox="0 0 {g["w"]} {g["h"]}" role="img" aria-label="A recording and its sentence. Each word lights up while it is said.">'
           f'<rect x=".5" y=".5" width="{g["w"] - 1}" height="{g["h"] - 1}" rx="27.5" fill="{c["card"]}" stroke="{c["edge"]}"/>{body}</svg>\n')
    out = OUT / name
    out.write_text(svg, encoding="utf-8")
    print(f"{name}  {len(svg) / 1000:.0f} kB  {total:.1f} s")
    return out


if __name__ == "__main__":
    for tail, c in (("", DAY), ("-dark", NIGHT)):
        for size, g in (("", WIDE), ("-compact", SLIM)):
            picture(f"heard{size}{tail}.svg", g, c)
            picture(f"heard-still{size}{tail}.svg", g, c, still=2)
