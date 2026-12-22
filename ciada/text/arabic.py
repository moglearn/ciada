"""Arabic-script reader: one consonant per letter, by table.

Arabic, Urdu, Persian, Pashto, Sindhi and Hebrew are normally written without their short vowels, so this reader returns the
consonant skeleton plus the long vowels the spelling does show. `choose.insert_vowels` then lets
the recording supply the short vowels. Vowel marks are used when the text has them.
"""

from __future__ import annotations

import re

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

# Persian: Urdu's values, long a is a back vowel, و is v, and a final ه is a vowel
_PERSIAN = dict(_URDU)
_PERSIAN.update({"ا": "ɒ", "آ": "ɒ", "ك": "k", "ي": "ي", "ۀ": "e", "ة": "e", "ه": "h", "ھ": "h", "ئ": "ʔ", "ء": "ʔ"})
_PASHTO = dict(_PERSIAN)
_PASHTO.update({
    "ا": "ɑ", "آ": "ɑ", "ټ": "ʈ", "ډ": "ɖ", "ړ": "ɽ", "ڼ": "ɳ", "ښ": "ʂ", "ږ": "ʐ", "څ": "t s", "ځ": "d z", "ګ": "ɡ",
    "ې": "e", "ۍ": "ə j", "ئ": "j", "ۀ": "ə", "ء": "",
})
_SINDHI = dict(_URDU)
_SINDHI.update({
    "ٻ": "ɓ", "ڀ": "bʱ", "ٺ": "ʈʰ", "ٽ": "ʈ", "ٿ": "tʰ", "ڄ": "ʄ", "ڃ": "ɲ", "ڇ": "tʃʰ", "ڊ": "ɖ", "ڌ": "dʱ", "ڍ": "ɖʱ", "ڏ": "ɗ",
    "ڙ": "ɽ", "ڦ": "pʰ", "ڪ": "k", "ک": "kʰ", "ڳ": "ɠ", "ڱ": "ŋ", "ڻ": "ɳ", "ه": "h", "ي": "ي", "۾": "m e", "۽": "a i",
})
_TABLES = {"ur": _URDU, "fa": _PERSIAN, "ps": _PASHTO, "sd": _SINDHI}
_O_AFTER_CONSONANT = {"ur": "o", "sd": "o"}  # what و is after a consonant; u elsewhere
_W = {"fa": "v"}  # what و is as a consonant; w elsewhere
_LONG = "اوىيیې"

_HEBREW = {
    "א": "", "ב": "v", "ג": "ɡ", "ד": "d", "ה": "h", "ז": "z", "ח": "x", "ט": "t", "כ": "x", "ך": "x", "ל": "l", "מ": "m", "ם": "m",
    "נ": "n", "ן": "n", "ס": "s", "ע": "", "פ": "f", "ף": "f", "צ": "t s", "ץ": "t s", "ק": "k", "ר": "ʁ", "ש": "ʃ", "ת": "t",
    # vowel points, when written
    "\u05b0": "", "\u05b1": "e", "\u05b2": "a", "\u05b3": "o", "\u05b4": "i", "\u05b5": "e", "\u05b6": "e", "\u05b7": "a",
    "\u05b8": "a", "\u05b9": "o", "\u05ba": "o", "\u05bb": "u",
}  # fmt: skip
_HEBREW_HARD_START = {"ב": "b", "כ": "k", "פ": "p"}  # said hard at the start of a word
# The commonest words, whose vowels the letters do not show at all (written without points).
_HEBREW_WORDS = {w: s.split() for w, s in (pair.split("=") for pair in (
    "את=e t|לא=l o|אני=a n i|זה=z e|של=ʃ e l|אבל=a v a l|מה=m a|גם=ɡ a m|הוא=h u|היא=h i|כן=k e n|הזה=h a z e|כל=k o l|"
    "אנחנו=a n a x n u|רק=ʁ a k|על=a l|אז=a z|יש=j e ʃ|אין=e n|מי=m i|כבר=k v a ʁ|עם=i m|אם=i m|שלי=ʃ e l i|שלו=ʃ e l o|"
    "זאת=z o t|או=o|כי=k i|אתה=a t a|הם=h e m|עוד=o d|כמו=k m o|אחד=e x a d|היה=h a j a|אל=e l|לי=l i|לו=l o|לך=l e x a|"
    "שלא=ʃ e l o|אותו=o t o|אותם=o t a m|אותה=o t a|איך=e x|למה=l a m a|פה=p o|שם=ʃ a m|כך=k a x|בין=b e n|עד=a d|"
    "יותר=j o t e ʁ|מאוד=m e o d|אחרי=a x a ʁ e|לפני=l i f n e|שזה=ʃ e z e|וגם=v e ɡ a m|טוב=t o v|היום=h a j o m|"
    "צריך=t s a ʁ i x|אפשר=e f ʃ a ʁ|האלה=h a e l e|להיות=l i h j o t|יודע=j o d e a|אומר=o m e ʁ|הזאת=h a z o t|"
    "אלה=e l e|אנשים=a n a ʃ i m|דבר=d a v a ʁ|שהוא=ʃ e h u|שהיא=ʃ e h i|אתם=a t e m|הייתה=h a j t a|היו=h a j u|בזה=b a z e|"
    "ולא=v e l o|אחת=a x a t|שני=ʃ n e|כדי=k d e|בגלל=b i ɡ l a l|תודה=t o d a|בסדר=b e s e d e ʁ|עכשיו=a x ʃ a v|ככה=k a x a"
).split("|"))}
_HEBREW_GERESH = {"ɡ": "dʒ", "z": "ʒ", "s": "tʃ"}  # ג׳ ז׳ צ׳

_SHADDA = "\u0651"
_FATHA, _DAMMA, _KASRA = "\u064e", "\u064f", "\u0650"
_MARKS = "\u064b-\u0652"


def _with_marks(word: str) -> str:
    """Text that carries its vowel marks, made ready for the letter-by-letter table: a long vowel is
    written as a mark plus a letter and must be read once, and the l of the article is not said
    before a doubled letter."""
    word = re.sub("([\u064b-\u0650])" + _SHADDA, _SHADDA + "\\1", word)  # the doubling mark first, however the text orders them
    w = word.replace("\u064b\u0627", "\u064b").replace("\u0627\u064b", "\u064b").replace("\u0627" + _FATHA, "\u0627").replace("\u0670", "")
    w = re.sub("\u0627\u0644(?=." + _SHADDA + ")", "\u0627", w)
    w = re.sub(_FATHA + "\u0629(?=[" + _MARKS + "])", _FATHA + "\u062a", w).replace(_FATHA + "\u0629", "\u0629")
    w = re.sub(_FATHA + "(?=[\u0627\u0649](?![" + _MARKS + "]))", "", w)
    w = re.sub(_KASRA + "(?=\u064a(?![" + _MARKS + "]))", "", w)
    return re.sub(_DAMMA + "(?=\u0648(?![" + _MARKS + "]))", "", w)


_URDU_FINAL_H = "ہۂۃ"
# The commonest Urdu words that the letter table reads wrongly.
_URDU_WORDS = {w: s.split() for w, s in (pair.split("=") for pair in (
    "کہ=k e|نہ=n a|یہ=j e|وہ=w o|و=o|پہ=p e|بہ=b a|چہ=tʃ e|اور=o r|اوپر=u p a r|ایک=e k|این=i n|ایم=e m|کیوں=k j u|کیونکہ=k j u n k e|کیا=k j a|"
    "پیار=p j a r|پیارے=p j a r e|پیارا=p j a r a|پیاری=p j a r i|پیاس=p j a s|دھیان=d j a n|نہیں=n a h i|کہیں=k a h i|یہیں=j a h i|وہیں=w a h i|تھیں=t i|گئیں=ɡ a i|"
    "گئی=ɡ a i|گئے=ɡ a e|گیا=ɡ a j a|نئی=n a i|نئے=n a e|کئی=k a i|لئے=l i e|کیلئے=k e l i e|چاہئے=tʃ a h i e|ہوئی=h u i|ہوئے=h u e|ہوا=h u a|ہوں=h u|ہے=h e|ہیں=h e|میں=m e|"
    "بلکہ=b a l k e|حالانکہ=h a l a n k e|چونکہ=tʃ u n k e|تاکہ=t a k e|جبکہ=dʒ a b k e|اگرچہ=a ɡ a r tʃ e|چنانچہ=tʃ u n a n tʃ e"
).split("|"))}  # fmt: skip


def _urdu(word: str) -> str:
    """Urdu spelling made ready for the letter table: letters that only carry or stand for a vowel."""
    if word[0] == "آ":
        word = "ا" + word[1:]  # a long a, no catch in the throat before it
    elif len(word) > 2 and word[:2] in ("ای", "او") and word[2] not in "اویےئںؤ":
        word = ("ے" if word[1] == "ی" else "ۆ") + word[2:]  # the alif carries the vowel after it
    elif len(word) > 1 and word[0] == "ع" and word[1] not in "اآیوے":
        word = "ا" + word[1:]
    if len(word) > 3 and word.endswith("یں"):
        word = word[:-2] + "ے"  # the plural and the verb ending
    if len(word) > 2 and word[-1] == "ع" and word[-2] not in "اویے":
        word = word[:-1] + "ا"
    return word


def is_vowel(sound: str) -> bool:
    return bool(sound) and sound[0] in VOWELS


def read_arabic_script(word: str, lang: str = "ar") -> list[str] | None:
    """Sounds of one word written in Arabic script, or None if it holds a character the
    table does not know (the caller then treats the word as unreadable).

    lang: "ur" Urdu, "fa" Persian, "ps" Pashto, "sd" Sindhi; anything else reads as Arabic.
    """
    table = _TABLES.get(lang, _ARABIC)
    word = str(word)
    if lang not in _TABLES and re.search("[" + _MARKS + "]", word):
        word = _with_marks(word)
    if lang == "ur" and word:
        if word in _URDU_WORDS:
            return list(_URDU_WORDS[word])
        word = _urdu(word)
    if lang == "ur" and len(word) > 2 and word[-1] in _URDU_FINAL_H:
        word = word[:-1] + "ا"  # a final h-letter is a vowel in Urdu
    out: list[str] = []
    if lang in ("fa", "ps"):
        if word == "و":
            return ["o" if lang == "fa" else "a", "w"][: 1 if lang == "fa" else 2]
        if len(word) > 1 and word[0] == "ا":  # a first alef only carries a vowel
            out.append("i" if word[1] in "یيى" else "u" if word[1] == "و" else "a")
            word = word[2:] if word[1] in "یيىو" else word[1:]
        if len(word) > 1 and word[-1] in "هہ" and word[-2] not in _LONG:
            word = word[:-1]
            tail = ["e" if lang == "fa" else "a"]  # a final h-letter after a consonant is a vowel
        else:
            tail = []
    else:
        tail = []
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
            out.append(_O_AFTER_CONSONANT.get(lang, "u") if after_consonant else _W.get(lang, "w"))
        elif sound is None:
            return None
        else:
            out.extend(sound.split())
    if lang == "ur" and len(out) > 1 and word[-2:] == "ئی" and out[-1] == "j":
        out[-1] = "i"  # koi, bhai: a vowel of its own
    return (out + tail) or None


def read_hebrew(word: str) -> list[str] | None:
    """Sounds of one word in Hebrew letters: the consonants, the vowels the letters do show (ו י and a
    final ה), and vowel points when the text has them. `choose.insert_vowels` supplies the rest."""
    import unicodedata

    w = [c for c in unicodedata.normalize("NFD", str(word).strip()) if c not in "\u05bc\u05bd\u05bf\u05c1\u05c2\u05be-\"״"]
    if "".join(w) in _HEBREW_WORDS:
        return list(_HEBREW_WORDS["".join(w)])
    out: list[str] = []
    n = len(w)
    letters = [k for k, c in enumerate(w) if "א" <= c <= "ת"]
    if not letters:
        return None
    first, last = letters[0], letters[-1]
    for k, c in enumerate(w):
        after_consonant = bool(out) and not is_vowel(out[-1])
        if k and w[k - 1] == "ו" and c in "\u05b9\u05ba":
            continue  # the point on a vowel ו, already read
        if c in "׳'’":
            if out and out[-1] in _HEBREW_GERESH:
                out[-1] = _HEBREW_GERESH[out[-1]]
                if out[-1] == "tʃ" and len(out) > 1 and out[-2] == "t":
                    del out[-2]
            continue
        if c not in _HEBREW and c not in "וי":
            return None
        if c == "ו":
            if k + 1 < n and w[k + 1] == "ו":
                continue  # doubled: one v
            pointed = k + 1 < n and w[k + 1] in "\u05b9\u05ba"
            out.append("o" if after_consonant or pointed else "v")
        elif c == "י":
            if not (k + 1 < n and w[k + 1] == "י" and after_consonant):
                out.append("i" if after_consonant else "j")
        elif c == "ה" and k == last and k != first:
            if after_consonant:
                out.append("a")  # a last ה only marks a vowel
        elif c in "אע" and k == last and k != first and after_consonant:
            out.append("a")  # a last א or ע after a consonant: the word ends in a vowel, most often a
        elif c in "אע" and k == first and n > 1:
            out.append("ʔ")  # keeps a place for the vowel the word starts with
        elif k == first and c in _HEBREW_HARD_START:
            out.append(_HEBREW_HARD_START[c])
        else:
            out.extend(_HEBREW[c].split())
    return out or None
