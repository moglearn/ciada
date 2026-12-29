"""Thai reader: a word in Thai script to sounds, by rule.

Thai writes vowels before, above, below and after the consonant they follow, leaves some vowels
out, and puts no spaces between syllables. This reader walks through the word one syllable at a
time. Tones and vowel length are dropped: they do not move word edges.
"""

from __future__ import annotations

import re

# consonant -> (sound opening a syllable, sound closing one)
_C: dict[str, tuple[str, str]] = {}
for _letters, _open, _close in (
    ("ก", "k", "k̚"), ("ขฃคฅฆ", "kʰ", "k̚"), ("ง", "ŋ", "ŋ"), ("จ", "t͡ɕ", "t̚"), ("ฉชฌ", "t͡ɕʰ", "t̚"),
    ("ซศษส", "s", "t̚"), ("ญ", "j", "n"), ("ฎด", "d", "t̚"), ("ฏต", "t", "t̚"), ("ฐฑฒถทธ", "tʰ", "t̚"),
    ("ณน", "n", "n"), ("บ", "b", "p̚"), ("ป", "p", "p̚"), ("ผพภ", "pʰ", "p̚"), ("ฝฟ", "f", "p̚"),
    ("ม", "m", "m"), ("ย", "j", "j"), ("ร", "r", "n"), ("ลฬ", "l", "n"), ("ว", "w", "w"),
    ("หฮ", "h", ""), ("อ", "ʔ", ""),
):
    for _l in _letters:
        _C[_l] = (_open, _close)

_BEFORE = set("เแโใไ")  # vowels written before the consonant
_MARKS = set("ะัาำิีึืุู็")  # vowels written above, below or after
_TONE = set("่้๊๋")
_SILENT = "์"
_SKIP = set("ๆฯ")
_SILENT_WITH_R = set("ตท")
_RI_AFTER = set("กตทปศส")
_SONORANT = set("งญนมยรลว")
_CLUSTER_FIRST = set("กขคตปผพ")
_CLUSTER_SECOND = set("รลว")
_SIMPLE = {"ิ": "i", "ี": "i", "ึ": "ɯ", "ื": "ɯ", "ุ": "u", "ู": "u", "า": "a"}
_SHORT = set("ิึุ")  # short vowels: a glottal stop follows at the end of a word
_SILENT_R_AFTER = set("สศซจ")
# common words whose spelling leaves out a vowel or closes a syllable twice, written the way they are said
_RESPELLED = dict(
    pair.split(":")
    for pair in (
        "สามารถ:สามาด พิจารณา:พิจาระนา รัฐบาล:รัดถะบาน ปกติ:ปกกะติ สหรัฐ:สะหะรัด สาธารณะ:สาทาระนะ พัฒนา:พัดทะนา วิทยาศาสตร์:วิดทะยาสาด วิทยาลัย:วิดทะยาไล "
        "มหาวิทยาลัย:มะหาวิดทะยาไล กิจกรรม:กิดจะกำ พลาสติก:พลาดสะติก เฉพาะ:ฉะเพาะ สมุทร:สะหมุด ศาสนา:สาดสะหนา ประวัติศาสตร์:ประหวัดติสาด โทรศัพท์:โทระสับ โทรทัศน์:โทระทัด "
        "ราชการ:ราดชะกาน คุณภาพ:คุนนะพาบ สุขภาพ:สุกขะพาบ ธุรกิจ:ทุระกิด เทศบาล:เทดสะบาน เกษตร:กะเสด ผลิต:ผะหลิด ตลาด:ตะหลาด ตลอด:ตะหลอด แสดง:สะแดง เสมอ:สะเหมอ "
        "แสวง:สะแหวง เสนอ:สะเหนอ เสมือน:สะเหมือน แถลง:ถะแหลง เฉลี่ย:ฉะเหลี่ย เฉลิม:ฉะเหลิม เผชิญ:ผะเชิน เจริญ:จะเริน รัฐมนตรี:รัดถะมนตรี กรกฎาคม:กะระกะดาคม "
        "พฤศจิกายน:พรึดสะจิกายน พฤษภาคม:พรึดสะพาคม มกราคม:มะกะราคม วัฒนธรรม:วัดทะนะทำ ธรรมชาติ:ทำมะชาด อุณหภูมิ:อุนหะพูม ภูมิ:พูม ปริมาณ:ปะริมาน ขบวน:ขะบวน เพชร:เพ็ด "
        "ผลไม้:ผนละไม้ อิสระ:อิดสะหระ มูลค่า:มูนละค่า สกปรก:สกกะปรก ปรารถนา:ปราดถะหนา เหตุ:เหด ชาติ:ชาด ญาติ:ยาด คมนาคม:คะมะนาคม กษัตริย์:กะสัด"
    ).split()
)
_INSIDE = sorted((w for w in _RESPELLED if len(w) > 4), key=len, reverse=True)  # these are respelled inside a longer word too


def _clean(word: str) -> str | None:
    out: list[str] = []
    for ch in word:
        if ch in _TONE or ch in _SKIP:
            continue
        if ch == _SILENT:  # cancels the consonant before it, with its vowel mark
            while out and out[-1] in _MARKS:
                out.pop()
            if out:
                gone = out.pop()
                if gone == "ร" and out and out[-1] in _SILENT_WITH_R:
                    out.pop()  # ...ตร์, ...ทร์
            continue
        if ch == "ฤ":
            out += ["ร", "ิ" if out and out[-1] in _RI_AFTER else "ึ"]
            continue
        if ch not in _C and ch not in _BEFORE and ch not in _MARKS:
            return None
        out.append(ch)
    return "".join(out)


def whole_am(text: str) -> str:
    """The vowel am as one character where it was typed as two, with the tone mark before it."""
    return re.sub("\u0e4d([\u0e48-\u0e4b]?)\u0e32", "\\1\u0e33", re.sub("([\u0e48-\u0e4b])\u0e4d\u0e32", "\\1\u0e33", text))


def read_thai(word: str) -> list[str] | None:
    """Sounds of one Thai word, or None if it holds anything but Thai letters."""
    word = whole_am(str(word).strip())
    if word in _RESPELLED:
        word = _RESPELLED[word]
    else:
        for w in _INSIDE:
            word = word.replace(w, _RESPELLED[w])
    s = _clean(word)
    if not s:
        return None
    n = len(s)
    out: list[str] = []
    at = lambda k: s[k] if 0 <= k < n else ""
    is_c = lambda k: at(k) in _C
    if n == 2 and s[0] in "หฮ" and is_c(1) and _C[s[1]][1] and s[1] not in "รอ":  # หก, หด
        return [_C[s[0]][0], "o", _C[s[1]][1]]
    marked = lambda k: at(k + 1) in _MARKS  # the consonant at k carries a written vowel
    o_vowel = lambda k: (  # ...or the vowel written อ (but not the อ of อย่า, อยู่)
        at(k + 1) == "อ" and not marked(k + 1) and not (at(k + 2) == "ย" and marked(k + 2))
    )

    def has_vowel(k: int) -> bool:
        return marked(k) or o_vowel(k) or (at(k + 1) == "ร" and at(k + 2) == "ร")

    def opens_pair(k: int) -> bool:
        """Do the consonants at k and k+1 open a syllable together (cluster, silent ห or ร)?"""
        a, b = at(k), at(k + 1)
        if not b or not has_vowel(k + 1):
            return False
        return (
            (a == "ห" and b in _SONORANT)
            or (a in _CLUSTER_FIRST and b in _CLUSTER_SECOND and not (b == "ว" and o_vowel(k + 1)))
            or (a in _SILENT_R_AFTER and b == "ร")
            or (a == "ท" and b == "ร")
        )

    def bare_run(k: int) -> int:
        """How many consonants from k on have no vowel of their own."""
        count = 0
        while is_c(k) and not has_vowel(k) and not opens_pair(k) and _C[at(k)][1]:
            count, k = count + 1, k + 1
        return count

    def can_close(k: int) -> bool:
        """Can the consonant at k close the syllable before it?

        Bare consonants pair up from the right as consonant-o-consonant, so the one at k is
        left over to close the syllable only when the run it starts has an odd length.
        """
        if not is_c(k) or not _C[at(k)][1] or has_vowel(k) or opens_pair(k):
            return False
        return bare_run(k) % 2 == 1

    def pairs_forward(k: int) -> bool:
        """Does the bare consonant at k take the next one as its closing consonant (with o between)?"""
        run = bare_run(k)
        if run < 2:
            return False
        if run % 2 == 0:
            return True
        at_end = k + run == n or at(k + run) in _BEFORE
        return not at_end  # ถนน: a + pair; รถพยา...: pair + a

    i = 0
    while i < n:
        before = ""
        if at(i) in _BEFORE:
            before, i = at(i), i + 1
        if not is_c(i):
            i += 1
            continue
        # opening consonant or cluster
        first = at(i)
        second = at(i + 1)
        opening = [_C[first][0]]
        j = i + 1
        whole_run = (  # กรง, ตรง: a cluster and one closing consonant, nothing else
            not before and bare_run(i) == 3 and i + 3 == n
            and first in _CLUSTER_FIRST and second in _CLUSTER_SECOND and second != "ว"
        )
        nucleus_after = second and (
            has_vowel(j) or (before and (j + 1 < n or before in "ใไ")) or whole_run
        )

        if first == "ห" and second in _SONORANT and (nucleus_after or (not before and bare_run(j) >= 2)):
            opening, j = [_C[second][0]], j + 1  # silent ห
        elif first == "อ" and second == "ย" and nucleus_after:
            opening, j = ["j"], j + 1
        elif first == "ท" and second == "ร" and has_vowel(j):
            opening, j = ["s"], j + 1
        elif first in _SILENT_R_AFTER and second == "ร" and has_vowel(j):
            j += 1  # silent ร
        elif first in _CLUSTER_FIRST and second in _CLUSTER_SECOND and nucleus_after and not (
            second == "ว" and not marked(j) and not before
        ):
            opening.append(_C[second][0])
            j += 1
        elif first in _CLUSTER_FIRST and second == "ร" and at(j + 1) == "ว" and can_close(j + 2):
            opening.append("r")  # ตรวจ
            j += 1
        pair = not before and (len(opening) == 2 and whole_run or pairs_forward(j - 1))
        i = j
        vowel: list[str] = []
        glottal = False  # a short open vowel ends in a glottal stop at the end of a word
        needs_close = False
        open_syllable = False
        c = at(i)
        if before == "เ":
            if c == "ี" and at(i + 1) == "ย":
                vowel, i = ["i", "a̯"], i + 2
            elif c == "ื" and at(i + 1) == "อ":
                vowel, i = ["ɯ", "a̯"], i + 2
            elif c == "ิ":
                vowel, i = ["ɤ"], i + 1
            elif c == "า" and at(i + 1) == "ะ":
                vowel, i, glottal, open_syllable = ["ɔ"], i + 2, True, True
            elif c == "า":
                vowel, i, open_syllable = ["a", "w"], i + 1, True
            elif c == "อ" and at(i + 1) == "ะ":
                vowel, i, glottal, open_syllable = ["ɤ"], i + 2, True, True
            elif c == "อ" and not marked(i):
                vowel, i = ["ɤ"], i + 1
            elif c == "ะ":
                vowel, i, glottal, open_syllable = ["e"], i + 1, True, True
            elif c == "ย" and not has_vowel(i):
                vowel, i, open_syllable = ["ɤ", "j"], i + 1, True
            else:
                vowel = ["e"]
                i += c == "็"
        elif before == "แ":
            vowel = ["ɛ"]
            if c == "ะ":
                i, glottal, open_syllable = i + 1, True, True
            i += at(i) == "็"
        elif before == "โ":
            vowel = ["o"]
            if c == "ะ":
                i, glottal, open_syllable = i + 1, True, True
        elif before in ("ใ", "ไ"):
            vowel, open_syllable = ["a", "j"], True
            i += c == "ย" and i + 1 == n
        elif c == "ั" and at(i + 1) == "ว":
            vowel, i = ["u", "a̯"], i + 2
        elif c == "ั":
            vowel, i, needs_close = ["a"], i + 1, True
        elif c == "ะ":
            vowel, i, glottal, open_syllable = ["a"], i + 1, True, True
        elif c == "ำ":
            vowel, i, open_syllable = ["a", "m"], i + 1, True
        elif c == "็":
            vowel, i = ["ɔ"], i + 1 + (at(i + 1) == "อ")
        elif c in _SIMPLE:
            vowel, i, glottal = [_SIMPLE[c]], i + 1, c in _SHORT
            if c == "ื" and at(i) == "อ" and not marked(i):
                i += 1
            elif c == "ิ" and at(i) == "ว" and i + 1 == n:
                vowel, i, open_syllable, glottal = ["i", "w"], i + 1, True, False
        elif c == "ร" and at(i + 1) == "ร":
            vowel, i = ["a"], i + 2
            if not can_close(i):
                vowel.append("n")
                open_syllable = True
        elif c == "อ" and not marked(i):
            vowel, i = ["ɔ"], i + 1
        elif c == "ว" and not has_vowel(i) and can_close(i + 1):
            vowel, i = ["u", "a̯"], i + 1
        elif c == "ร" and not has_vowel(i) and len(opening) == 1 and (
            i + 1 == n or at(i + 1) in _BEFORE or (is_c(i + 1) and has_vowel(i + 1))
        ):
            vowel, i, open_syllable = ["ɔ", "n"], i + 1, True  # ...จร, ...พร
        elif first == "บ" and c == "ร" and marked(i):
            vowel, open_syllable = ["ɔ"], True  # บริ...
        elif pair and is_c(i) and _C[c][1] and not has_vowel(i):
            vowel, needs_close = ["o"], True  # two bare consonants: the vowel between them is o
        else:
            vowel, open_syllable, glottal = ["a"], True, True  # a bare consonant on its own
        out += opening + vowel
        if open_syllable:
            if glottal and i >= n:
                out.append("ʔ")
        elif (needs_close or can_close(i)) and is_c(i) and _C[at(i)][1]:
            out.append(_C[at(i)][1])
            i += 1
        elif glottal and i >= n:
            out.append("ʔ")
    return out or None
