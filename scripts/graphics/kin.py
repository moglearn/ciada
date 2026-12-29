"""The names Ciada and Pronunciada as one drawing: Pronunciada ends in Ciada, and each name keeps its own mark.

    python scripts/graphics/kin.py FOLDER

kin("ciada") shows the Ciada logo, and the class "on" (or hovering a link marked data-kin) turns it into Pronunciada's.
kin("pronunciada") does the reverse. This writes the Pronunciada version to FOLDER, for that site's footer.
"""
from __future__ import annotations

import sys
from pathlib import Path

from logo import BOX, MARK, TRACKING, mark, outline, pronunciada

CSS = """
.kin{display:block;color:#000;height:21px;width:auto;overflow:visible}
.kin *{transition:transform .5s cubic-bezier(.3,.7,.2,1),opacity .3s}
.kin .big,.kin .pro{opacity:var(--o)}
.kin .big{--o:1}.kin .pro{--o:0}.kin .tl{transform:none}
.kin.long .nm{transform:translateX(var(--in))}
.kin.long .big{--o:0}.kin.long .pro{--o:1}.kin.long .tl{transform:translateX(var(--far))}
@media (hover:hover){
footer:has([data-kin]:hover) .kin:not(.long) .big{--o:0}
footer:has([data-kin]:hover) .kin:not(.long) .pro{--o:1}
footer:has([data-kin]:hover) .kin:not(.long) .tl{transform:translateX(var(--far))}
footer:has([data-kin]:hover) .kin:not(.long) .nm{transform:translateX(var(--in))}
footer:has([data-kin]:hover) .kin.long .big{--o:1}
footer:has([data-kin]:hover) .kin.long .pro{--o:0}
footer:has([data-kin]:hover) .kin.long :is(.tl,.nm){transform:none}
}
@media (prefers-reduced-motion:reduce){.kin *{transition:none}}
"""


def parts():
    """The pieces in font units: the mark, "C", "Pronunc" and "iada", and how far "iada" stands from the mark in each name"""
    big, big_w, upem = outline("C")
    pro, pro_w, _ = outline("Pronunc")
    end, end_w, _ = outline("iada")
    step = TRACKING * upem
    own, sign_w = mark(MARK * upem, "currentColor")
    other, _ = pronunciada(BOX * upem, "currentColor")
    sign = f'<g class="big">{own}</g><g class="pro">{other}</g>'
    return upem, sign, sign_w + 0.27 * upem, big, big_w + step, pro, pro_w + step, end, end_w


def frame(upem: int, width: float, tail: float) -> str:
    cap = 0.72 * upem
    top = cap / 2 + (BOX / 2 + 0.015) * upem
    return f"0 {-top:.0f} {width:.0f} {top + max(top - cap, tail * upem):.0f}"


def kin(first: str) -> str:
    upem, sign, at, big, big_w, pro, pro_w, end, end_w = parts()
    long = first == "pronunciada"
    cell = mark(MARK * upem, "")[1] - pronunciada(BOX * upem, "")[1]
    width = at + (pro_w - cell if long else big_w) + end_w
    return (f'<svg class="kin{" long" if long else ""}" viewBox="{frame(upem, width, 0)}" role="img" aria-label="{first.title()}" fill="currentColor">'
            f'<g transform="translate(0 {-0.36 * upem:.0f})">{sign}</g><g transform="translate({at:.0f} 0)"><g class="nm" style="--in:{-cell:.0f}px"><g class="big">{big}</g><g class="pro">{pro}</g>'
            f'<g transform="translate({big_w:.0f} 0)"><g class="tl" style="--far:{pro_w - big_w:.0f}px">{end}</g></g></g></g></svg>')


def name(quiet: str, color: str) -> str:
    """"Pronunciada" with the mark and its last five letters in color and the first six in quiet"""
    upem = parts()[0]
    sign, sign_w = pronunciada(BOX * upem, "currentColor")
    at = sign_w + 0.27 * upem
    a, a_w, _ = outline("Pronun")
    b, b_w, _ = outline("ciada")
    a_w += TRACKING * upem
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{frame(upem, at + a_w + b_w, 0)}" role="img" aria-label="Pronunciada">'
            f'<g color="{color}" transform="translate(0 {-0.36 * upem:.0f})">{sign}</g><g fill="{quiet}" transform="translate({at:.0f} 0)">{a}</g>'
            f'<g fill="{color}" transform="translate({at + a_w:.0f} 0)">{b}</g></svg>\n')


if __name__ == "__main__":
    out = Path(sys.argv[1])
    (out / "kin.svg").write_text(kin("pronunciada") + "\n", encoding="utf-8")
    (out / "kin.css").write_text(CSS, encoding="utf-8")
