"""Cantonese reader: Jyutping syllables to sounds, by table.

Characters are turned into Jyutping by a separate tool (for example pycantonese); this module
only maps the romanization, so it has no dependency of its own. Tones are dropped: they do not
move word edges.
"""

from __future__ import annotations

_INITIALS = {
    "gw": ["ɡ", "w"], "kw": ["kʰ", "w"], "ng": ["ŋ"],
    "b": ["b"], "p": ["pʰ"], "m": ["m"], "f": ["f"], "d": ["d"], "t": ["tʰ"], "n": ["n"],
    "l": ["l"], "g": ["ɡ"], "k": ["kʰ"], "h": ["h"], "w": ["w"], "z": ["d͡z"],
    "c": ["t", "sʰ"], "s": ["s"], "j": ["j"],
}
_INITIALS_LONGEST_FIRST = sorted(_INITIALS, key=len, reverse=True)

_FINALS = {
    key: value.split(",")
    for key, value in (
        item.split(":")
        for item in (
            "aa:a aai:a,i aau:a,u aam:a,m aan:a,n aang:a,ŋ aap:a,p aat:a,t aak:a,k "
            "a:a ai:ɐ,i au:ɐ,u am:ɐ,m an:ɐ,n ang:ɐ,ŋ ap:ɐ,p at:ɐ,t ak:ɐ,k "
            "e:ɛ ei:e,i eu:ɛ,u em:ɛ,m en:ɛ,n eng:ɛ,ŋ ep:ɛ,p et:ɛ,t ek:ɛ,k "
            "i:i iu:i,u im:i,m in:i,n ing:ɪ,ŋ ip:i,p it:i,t ik:ɪ,k "
            "o:ɔ oi:ɔ,i ou:o,u om:ɔ,m on:ɔ,n ong:ɔ,ŋ op:ɔ,p ot:ɔ,t ok:ɔ,k "
            "u:u ui:u,i um:u,m un:u,n ung:ʊ,ŋ up:u,p ut:u,t uk:ʊ,k "
            "oe:œ oeng:œ,ŋ oet:œ,t oek:œ,k eoi:ɵ,y eon:ɵ,n eot:ɵ,t "
            "yu:y yun:y,n yut:y,t m:m̩ ng:ŋ"
        ).split()
    )
}


def read_jyutping(syllable: str) -> list[str] | None:
    """Sounds of one Jyutping syllable ("gwong2", "m4", "ngo5"), or None if it is not Jyutping."""
    s = str(syllable).strip().lower().rstrip("0123456789")
    if not s:
        return None
    if s in ("m", "ng"):  # syllabic nasals
        return list(_FINALS[s])
    for initial in _INITIALS_LONGEST_FIRST:
        rest = s[len(initial):]
        if s.startswith(initial) and rest in _FINALS:
            return _INITIALS[initial] + _FINALS[rest]
    final = _FINALS.get(s)
    return list(final) if final else None
