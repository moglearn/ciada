"""French reader: a written word to sounds, by spelling rules.

French spelling is regular going from letters to sounds: letter groups have fixed readings,
most final consonants are silent, and a vowel before n or m is nasal unless another vowel
follows. The rules here cover that, with a short list of common words that break them.
Liaison between words is not applied by the reader; `french_ways` lists where it can be heard.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from .arabic import is_vowel

# "É", "È" and "M" are placeholders for endings: -er/-ez (e), -et/-aient (ɛ) and -ment
_VOWEL_LETTERS = set("aàâeéèêëiîïoôuùûüyœæÉÈ")
_CONSONANT_LETTERS = set("bcçdfghjklmnpqrstvwxzM")
_FOREIGN = {"á": "a", "í": "i", "ó": "o", "ú": "u", "ì": "i", "ò": "o", "ñ": "n", "ã": "a", "ä": "a", "ö": "o"}
_SILENT_FINAL = set("sxtdpzg")
_SOFT = set("eiéèêëyîïÉÈ")  # c and g are soft before these
_E_WORDS = {"le", "de", "se", "ce", "je", "me", "te", "ne", "que"}  # short words that keep their e
_WHOLE = {
    "football": ["f", "u", "t", "b", "o", "l"], "messieurs": ["m", "e", "s", "j", "ø"], "aiguille": ["ɛ", "ɡ", "ɥ", "i", "j"], "aiguilles": ["ɛ", "ɡ", "ɥ", "i", "j"],
    "et": ["e"], "est": ["ɛ"], "es": ["ɛ"], "les": ["l", "e"], "des": ["d", "e"], "mes": ["m", "e"],
    "tes": ["t", "e"], "ses": ["s", "e"], "ces": ["s", "e"], "un": ["œ̃"], "en": ["ɑ̃"],
    "on": ["ɔ̃"], "y": ["i"], "ou": ["u"], "où": ["u"], "eu": ["y"],
    "ont": ["ɔ̃"], "sont": ["s", "ɔ̃"], "font": ["f", "ɔ̃"], "vont": ["v", "ɔ̃"],
    "monsieur": ["m", "ə", "s", "j", "ø"], "femme": ["f", "a", "m"], "fils": ["f", "i", "s"],
    "tous": ["t", "u"], "plus": ["p", "l", "y"], "pays": ["p", "e", "i"], "ville": ["v", "i", "l"],
    "mille": ["m", "i", "l"], "sept": ["s", "ɛ", "t"], "huit": ["ɥ", "i", "t"], "six": ["s", "i", "s"],
    "dix": ["d", "i", "s"], "cinq": ["s", "ɛ̃", "k"], "donc": ["d", "ɔ̃", "k"], "sens": ["s", "ɑ̃", "s"],
    "second": ["s", "ə", "ɡ", "ɔ̃"], "seconde": ["s", "ə", "ɡ", "ɔ̃", "d"], "temps": ["t", "ɑ̃"],
    "corps": ["k", "ɔ", "ʁ"], "œil": ["œ", "j"], "outil": ["u", "t", "i"], "outils": ["u", "t", "i"],
    "gentil": ["ʒ", "ɑ̃", "t", "i"], "août": ["u", "t"], "fait": ["f", "ɛ"], "eux": ["ø"],
    "aujourd'hui": ["o", "ʒ", "u", "ʁ", "d", "ɥ", "i"], "ouest": ["w", "ɛ", "s", "t"],
    "est-ce": ["ɛ", "s"], "peut-être": ["p", "ø", "t", "ɛ", "t", "ʁ"], "tout": ["t", "u"], "album": ["a", "l", "b", "ɔ", "m"],
}
_ER_KEPT = {"mer", "fer", "ver", "cher", "hier", "hiver", "fier", "amer", "enfer", "super", "cancer", "leader"}
# -ent said as a nasal vowel (nouns, adjectives, adverbs); other -ent endings are silent verb endings
_ENT_SAID = {
    "souvent", "argent", "agent", "accent", "récent", "présent", "absent", "différent", "évident",
    "excellent", "parent", "talent", "patient", "client", "orient", "content", "président", "résident",
    "incident", "accident", "occident", "continent", "permanent", "apparent", "urgent", "innocent",
    "adolescent", "violent", "équivalent", "serpent", "torrent", "couvent", "précédent",
    "fréquent", "prudent", "intelligent", "puissant", "transparent", "concurrent", "ardent",
}
_MENT_VERBS = {"aiment", "forment", "ferment", "estiment", "nomment", "expriment", "consomment", "dorment", "confirment", "affirment", "réclament"}
# -ill- said "il" and not "iy", and ch said "k", are both a matter of the word
_ILL_AS_IL = re.compile(r"^(m|b|tr)illi(on|ard)|^mill[eéi]|^(sé|be?lle|deaux|trou|neu|char?le|abbe|albert|gran|bidon)?ville?|^villa|^tranquill|^gilles?$|^lille|^achille|^bacill|^distill|^oscill|^vacill|^instill|^pupill|^capill|^codicill|^maxill|^williams?$|^syll")
_CH_AS_K = re.compile(r"^arch(é[oé]|a[nï]|e[oé]|on)|^orch[ei]|^ch(œ|or|ao|a[ml]d|iro)|^écho(s?$|gra|lo)|^psych|^te?chn|^schiz|^mach[ia]v|^zurich|^munich|bach$|^eucha|^tachy|^brachi|^trach")
_ELISION = {
    "l": ["l"], "d": ["d"], "j": ["ʒ"], "m": ["m"], "t": ["t"], "s": ["s"], "n": ["n"], "c": ["s"],
    "qu": ["k"], "jusqu": ["ʒ", "y", "s", "k"], "lorsqu": ["l", "ɔ", "ʁ", "s", "k"],
    "puisqu": ["p", "ɥ", "i", "s", "k"], "quelqu": ["k", "ɛ", "l", "k"],
}


def _is_v(ch: str) -> bool:
    return ch in _VOWEL_LETTERS


def _is_c(ch: str) -> bool:
    return ch in _CONSONANT_LETTERS


def _ending(w: str) -> str:
    """Rewrite the end of the word: drop what is not said, mark the endings said as one sound."""
    n = len(w)
    if w.endswith("ment") and n > 5 and w not in _MENT_VERBS:
        return w[:-4] + "M"
    if w.endswith("ments") and n > 6:
        return w[:-5] + "M"
    if w.endswith("aient"):
        return w[:-5] + "È"
    if w.endswith("èrent"):
        return w[:-3]
    if w.endswith("er") and n > 3 and w not in _ER_KEPT:
        return w[:-2] + "É"
    if w.endswith("ers") and n > 4 and not w.endswith("vers"):
        return w[:-3] + "É"
    if w.endswith(("ez", "ed")) and n > 2:
        return w[:-2] + "É"
    if w.endswith("et") and n > 2:
        return w[:-2] + "È"
    if w.endswith("ets") and n > 3:
        return w[:-3] + "È"
    if w.endswith(("spect", "spects")):
        return w[: w.rindex("spect") + 2] + "È"
    if w.endswith("es") and n > 3:
        return w[:-1]
    if w.endswith("ents") and n > 5:
        return w[:-2]
    if w.endswith("ent") and n > 3:
        if n <= 4 or w in _ENT_SAID or w.endswith(("vient", "tient")):
            return w[:-1]
        return w[:-2]
    while len(w) > 1 and w[-1] in _SILENT_FINAL and not w.endswith(("ct", "pt", "st", "rd", "rt", "rs", "ng", "nc")):
        w = w[:-1]
    if w.endswith(("rd", "rt", "rs", "ng", "nc")) and len(w) > 2:
        w = w[:-1]
    return w


def _read(w: str, keep_final_e: bool) -> list[str] | None:
    out: list[str] = []
    n = len(w)
    at = lambda k: w[k] if 0 <= k < n else ""
    i = 0
    while i < n:
        c, nxt, prev, rest = at(i), at(i + 1), at(i - 1), w[i:]

        def nasal(size: int) -> bool:
            """Is the vowel + n/m group of this size nasal (no vowel and no second n/m after it)?"""
            after = at(i + size)
            return not _is_v(after) and after not in ("n", "m", "h")

        if c == "É":
            out.append("e"); i += 1
        elif c == "È":
            out.append("ɛ"); i += 1
        elif c == "M":
            out += ["m", "ɑ̃"]; i += 1
        elif rest.startswith("eau"):
            out.append("o"); i += 3
        elif rest.startswith(("oeu", "œu")):
            size = 3 if c == "o" else 2
            out.append("œ" if at(i + size) in ("r", "f", "v", "l") else "ø"); i += size
        elif rest.startswith("oin") and nasal(3):
            out += ["w", "ɛ̃"]; i += 3
        elif rest.startswith(("ain", "ein", "aim")) and nasal(3):
            out.append("ɛ̃"); i += 3
        elif rest.startswith("ienc"):
            out += ["j", "ɑ̃"]; i += 3
        elif rest.startswith("ien") and nasal(3):
            out += ["j", "ɛ̃"]; i += 3
        elif rest.startswith(("oi", "oî")):
            out += ["w", "a"]; i += 2
        elif rest.startswith("oy") and _is_v(at(i + 2)):
            out += ["w", "a", "j"]; i += 2
        elif rest.startswith("ay") and _is_v(at(i + 2)):
            out += ["ɛ", "j"]; i += 2
        elif rest.startswith("aill"):
            out += ["a", "j"]; i += 4
        elif rest == "ail":
            out += ["a", "j"]; i += 3
        elif rest.startswith("eill"):
            out += ["ɛ", "j"]; i += 4
        elif rest == "eil":
            out += ["ɛ", "j"]; i += 3
        elif rest.startswith(("euill", "ueill")):
            out += ["œ", "j"]; i += 5
        elif rest in ("euil", "ueil"):
            out += ["œ", "j"]; i += 4
        elif rest.startswith("ouill"):
            out += ["u", "j"]; i += 5
        elif rest.startswith("au"):
            out.append("o"); i += 2
        elif rest.startswith(("ai", "aî", "ei")):
            out.append("ɛ"); i += 2
        elif rest.startswith(("ou", "où", "oû")):
            after = at(i + 2)
            out.append("w" if _is_v(after) and not (after == "e" and i + 3 >= n) else "u"); i += 2
        elif rest.startswith("eu"):
            out.append("œ" if at(i + 2) in ("r", "f", "v", "l", "n", "b", "p") else "ø"); i += 2
        elif rest == "um":
            out += ["ɔ", "m"]; i += 2
        elif c in "aà" and nxt in ("n", "m") and nasal(2):
            out.append("ɑ̃"); i += 2
        elif c == "e" and nxt in ("n", "m") and nasal(2):
            out.append("ɑ̃"); i += 2
        elif c in "iîy" and nxt in ("n", "m") and nasal(2):
            out.append("ɛ̃"); i += 2
        elif c in "oô" and nxt in ("n", "m") and nasal(2):
            out.append("ɔ̃"); i += 2
        elif c == "u" and nxt in ("n", "m") and nasal(2):
            out.append("œ̃"); i += 2
        elif c in "aàâ":
            out.append("a"); i += 1
        elif c == "é":
            out.append("e"); i += 1
        elif c in "èêë":
            out.append("ɛ"); i += 1
        elif c == "e":
            after = at(i + 2)
            if i + 1 == n:
                if keep_final_e:
                    out.append("ə")
            elif nxt == "M":  # said only after two different consonants: simplement
                if _is_c(prev) and _is_c(at(i - 2)) and prev != at(i - 2):
                    out.append("ə")
            elif _is_v(nxt):
                pass
            elif i == 0 and rest.startswith(("ess", "eff")):
                out.append("e")
            elif nxt == "x" or i + 2 == n or (_is_c(after) and not (after in "rl" and nxt not in "rl")):
                out.append("ɛ")  # closed syllable
            else:
                out.append("ə")
            i += 1
        elif c in "iîï":
            if rest.startswith("ill") and _is_c(prev) and _ILL_AS_IL.match(w):
                out += ["i", "l"]; i += 3
                continue
            if rest.startswith("ill") and _is_c(prev):
                out += ["i", "j"]; i += 3
                continue
            if _is_v(nxt) and not (nxt == "e" and i + 2 == n):
                out += ["i", "j"] if prev in ("r", "l") and _is_c(at(i - 2)) and at(i - 2) != "l" else ["j"]
            else:
                out.append("i")
            i += 1
        elif c == "y":
            out.append("j" if _is_v(nxt) else "i"); i += 1
        elif c in "oô":
            closed_o = c == "ô" or i + 1 == n or (nxt == "s" and _is_v(at(i + 2)))
            out.append("o" if closed_o else "ɔ"); i += 1
        elif c in "uùûü":
            glide = nxt in ("i", "î") or (_is_c(prev) and _is_v(nxt) and not (nxt == "e" and i + 2 == n))
            out.append("ɥ" if glide else "y"); i += 1
        elif c in "œæ":
            out.append("e"); i += 1
        elif rest.startswith("ch"):
            out.append("k" if at(i + 2) in ("r", "l") or _CH_AS_K.search(w) else "ʃ"); i += 2
        elif rest.startswith("ph"):
            out.append("f"); i += 2
        elif rest.startswith("th"):
            out.append("t"); i += 2
        elif rest.startswith("gn"):
            out.append("ɲ"); i += 2
        elif rest.startswith("qu"):
            out.append("k"); i += 2
        elif c == "q":
            out.append("k"); i += 1
        elif rest.startswith("gu") and at(i + 2) in _SOFT:
            out.append("ɡ"); i += 2
        elif rest.startswith("ge") and at(i + 2) in ("a", "o", "â", "ô"):
            out.append("ʒ"); i += 2
        elif c == "g":
            out.append("ʒ" if nxt in _SOFT else "ɡ"); i += 2 if nxt == "g" else 1
        elif c == "ç":
            out.append("s"); i += 1
        elif rest.startswith("cc") and at(i + 2) in _SOFT:
            out += ["k", "s"]; i += 2
        elif c == "c":
            out.append("s" if nxt in _SOFT else "k"); i += 2 if nxt in ("c", "k", "q") else 1
        elif rest.startswith("sc") and at(i + 2) in _SOFT:
            out.append("s"); i += 2
        elif c == "s":
            if nxt == "s":
                out.append("s"); i += 2
            else:
                out.append("z" if _is_v(prev) and _is_v(nxt) else "s"); i += 1
        elif c == "t":
            if prev != "s" and rest.startswith(("tion", "tiel", "tieu", "tial", "tiaux")):
                out.append("s"); i += 1
            else:
                out.append("t"); i += 2 if nxt == "t" else 1
        elif c == "x":
            out += ["ɡ", "z"] if i == 1 and prev == "e" and (_is_v(nxt) or nxt == "h") else ["k", "s"]
            i += 1
        elif c == "h":
            i += 1
        elif c == "j":
            out.append("ʒ"); i += 1
        elif c == "r":
            out.append("ʁ"); i += 2 if nxt == "r" else 1
        elif c in "bdfklmnpvwz":
            out.append(c); i += 2 if nxt == c else 1
        else:
            return None
    return out


def read_french(word: str) -> list[str] | None:
    """Sounds of one French word ("simplement", "l'origine"), or None if it holds anything but French letters."""
    w = unicodedata.normalize("NFC", str(word).strip().lower()).replace("’", "'")
    w = "".join(_FOREIGN.get(ch, ch) for ch in w)
    if not w:
        return None
    if w in _WHOLE:
        return list(_WHOLE[w])
    out: list[str] = []
    for part in w.replace("-", " ").split():
        if "'" in part and part not in _WHOLE:
            head, _, part = part.partition("'")
            if head not in _ELISION:
                return None
            out += _ELISION[head]
            if not part:
                continue
        if part in _WHOLE:
            out += _WHOLE[part]
            continue
        if not all(_is_v(ch) or _is_c(ch) for ch in part):
            return None
        if len(part) > 5 and part.endswith("ing") and part[-4] != "o" and all(_is_v(ch) or _is_c(ch) for ch in part):  # parking, marketing
            stem = _read(part[:-3] + "i", False)  # with the i, so that the n of running is not a nasal vowel
            sounds = stem + ["ŋ"] if stem else None
        else:
            sounds = _read(part if part in _E_WORDS else _ending(part), part in _E_WORDS)
        if sounds is None:
            return None
        out += sounds
    return out or None


_LINKS = {"s": "z", "x": "z", "z": "z", "t": "t", "d": "t", "n": "n", "p": "p"}  # silent last letter: the sound it links with
_NASAL = "\u0303"


def french_ways(words: Sequence[str], sounds: Sequence[Sequence[str]]) -> dict[int, list[list[str]]]:
    """Words whose silent last consonant may be said because the next word begins with a vowel
    ("les amis"): word index -> the other way to say it. Whether it was said is for the recording to
    tell (`choose.prefer`): many of these links are optional, and an h may forbid one."""
    out: dict[int, list[list[str]]] = {}
    for k, (word, own) in enumerate(zip(words, sounds)):
        w, after = word.lower(), sounds[k + 1] if k + 1 < len(sounds) else None
        if not own:
            continue
        if not is_vowel(own[-1]) or not after or not (is_vowel(after[0]) or after[0] in ("j", "w", "ɥ")) or w == "et":
            continue
        link = "ʁ" if w[-1:] == "r" and own[-1] == "e" else _LINKS.get(w[-1:])  # ʁ: premier
        if link == "n" and _NASAL not in unicodedata.normalize("NFD", own[-1]):
            continue
        if link:
            out[k] = [[*own, link]]
    return out
