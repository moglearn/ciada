"""Arabic-script reader: one consonant per letter, by table.

Arabic and Urdu are normally written without their short vowels, so this reader returns the
consonant skeleton plus the long vowels the spelling does show. `choose.insert_vowels` then lets
the recording supply the short vowels. Vowel marks are used when the text has them.
"""

from __future__ import annotations

VOWELS = frozenset("aeiouɑɛɪʊəɔæyøɯɤɐɒʌœɵ")

_ARABIC = {
    "ا": "a", "أ": "ʔ", "إ": "ʔ", "آ": "ʔ a", "ء": "ʔ", "ؤ": "ʔ", "ئ": "ʔ",
    "ب": "b", "ت": "t", "ث": "θ", "ج": "dʒ", "ح": "ħ", "خ": "x", "د": "d", "ذ": "ð",
    "ر": "r", "ز": "z", "س": "s", "ش": "ʃ", "ص": "s", "ض": "d", "ط": "t", "ظ": "ð",
    "ع": "ʕ", "غ": "ɣ", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "ة": "a", "ى": "a",
    # vowel marks, when written
    "\u064e": "a", "\u064f": "u", "\u0650": "i",
    "\u064b": "a n", "\u064c": "u n", "\u064d": "i n",
    "\u0652": "", "\u0640": "", "\u0670": "a",
}

_URDU = dict(_ARABIC)
_URDU.update({
    "پ": "p", "چ": "tʃ", "ٹ": "ʈ", "ڈ": "ɖ", "ڑ": "ɽ", "ژ": "ʒ", "ک": "k", "گ": "ɡ",
    "ں": "", "ھ": "", "ہ": "h", "ۂ": "h", "ۃ": "h", "ے": "e", "ۓ": "e", "ۆ": "o", "ؤ": "o",
    # letters Urdu keeps from Arabic spelling but says differently
    "ث": "s", "ذ": "z", "ض": "z", "ظ": "z", "ح": "h", "ع": "", "ء": "", "ئ": "",
    "ی": "ي", "ى": "ي", "\u0654": "",
})

_SHADDA = "\u0651"
_URDU_FINAL_H = "ہۂۃ"


def is_vowel(sound: str) -> bool:
    return bool(sound) and sound[0] in VOWELS


def read_arabic_script(word: str, lang: str = "ar") -> list[str] | None:
    """Sounds of one word written in Arabic script, or None if it holds a character the
    table does not know (the caller then treats the word as unreadable).

    lang: "ur" for Urdu; anything else reads as Arabic.
    """
    table = _URDU if lang == "ur" else _ARABIC
    word = str(word)
    if lang == "ur" and len(word) > 2 and word[-1] in _URDU_FINAL_H:
        word = word[:-1] + "ا"  # a final h-letter is a vowel in Urdu
    out: list[str] = []
    for ch in word:
        if ch == _SHADDA:  # doubles the consonant before it
            if out:
                out.append(out[-1])
            continue
        sound = table.get(ch)
        after_consonant = bool(out) and not is_vowel(out[-1])
        if ch == "ي" or sound == "ي":  # long vowel after a consonant, glide elsewhere
            out.append("i" if after_consonant else "j")
        elif ch == "و":
            out.append(("o" if lang == "ur" else "u") if after_consonant else "w")
        elif sound is None:
            return None
        else:
            out.extend(sound.split())
    return out or None
