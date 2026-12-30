import unicodedata

import numpy as np
import pytest

from ciada.aligner import _open, spell
from ciada.text import (
    LANGUAGES,
    OTHER_WAYS,
    sounds_for,
    ctc_log_prob,
    fill_unreadable,
    heard_units,
    insert_vowels,
    prefer,
    read_arabic_script,
    read_french,
    read_greek,
    read_hangul,
    read_jyutping,
    read_kana,
    read_pinyin,
    read_russian,
    read_spanish,
    read_tamil,
    read_thai,
    read_vietnamese,
)

# a toy model: column 0 is blank, then one column per sound
SOUNDS = ["b", "t", "k", "l", "m", "a", "i", "u", "s"]
ID = {s: i + 1 for i, s in enumerate(SOUNDS)}
units = lambda s: [ID[s]]
symbol = lambda u: SOUNDS[u - 1] if 1 <= u <= len(SOUNDS) else None


def frames(sounds, each=3, gap=1):
    """Log probabilities for a recording that says `sounds`, `each` frames per sound."""
    rows = []
    for s in sounds:
        rows += [ID[s]] * each + [0] * gap
    lp = np.full((len(rows), len(SOUNDS) + 1), np.log(0.01))
    lp[np.arange(len(rows)), rows] = np.log(0.9)
    return lp


def test_arabic_reads_the_consonants():
    assert read_arabic_script("كتب") == ["k", "t", "b"]
    assert read_arabic_script("بعد") == ["b", "ʕ", "d"]
    assert read_arabic_script("تكلّم") == ["t", "k", "l", "l", "m"]  # doubling mark
    assert read_arabic_script("كَتَبَ") == ["k", "a", "t", "a", "b", "a"]  # written vowels are used


def test_arabic_long_vowels_and_glides():
    assert read_arabic_script("نور") == ["n", "u", "r"]
    assert read_arabic_script("يوم") == ["j", "u", "m"]
    assert read_arabic_script("ولد") == ["w", "l", "d"]


def test_urdu_letters():
    assert read_arabic_script("پانی", "ur") == ["p", "a", "n", "i"]
    assert read_arabic_script("حصہ", "ur")[-1] == "a"  # a final h-letter is a vowel


def test_arabic_unknown_character():
    assert read_arabic_script("abc") is None
    assert read_arabic_script("١٢٣") is None


def test_jyutping():
    assert read_jyutping("gwong2") == ["ɡ", "w", "ɔ", "ŋ"]
    assert read_jyutping("m4") == ["m̩"]
    assert read_jyutping("ngo5") == ["ŋ", "ɔ"]
    assert read_jyutping("hei2") == ["h", "e", "i"]
    assert read_jyutping("xyz") is None


def test_ctc_prefers_what_was_said():
    lp = frames(["k", "a", "t"])
    said = ctc_log_prob(lp, [ID["k"], ID["a"], ID["t"]])
    assert said > ctc_log_prob(lp, [ID["k"], ID["t"]])
    assert said > ctc_log_prob(lp, [ID["k"], ID["i"], ID["t"]])
    assert heard_units(lp) == [ID["k"], ID["a"], ID["t"]]


def test_insert_vowels_takes_them_from_the_recording():
    lp = frames(["k", "a", "t", "a", "b"])
    span = [(0.0, len(lp) * 0.02 + 0.035)]
    assert insert_vowels([["k", "t", "b"]], span, lp, units) == [["k", "a", "t", "a", "b"]]


def test_insert_vowels_adds_nothing_when_none_was_said():
    lp = frames(["k", "t", "b"])
    span = [(0.0, len(lp) * 0.02 + 0.035)]
    assert insert_vowels([["k", "t", "b"]], span, lp, units) == [["k", "t", "b"]]


def test_fill_unreadable_token():
    lp = frames(["b", "a", "t", "s", "i", "k", "m", "a", "l"])
    words = [["b", "a", "t"], None, ["m", "a", "l"]]
    assert fill_unreadable(words, lp, units, symbol) == [["b", "a", "t"], ["s", "i", "k"], ["m", "a", "l"]]


def test_fill_unreadable_at_the_edges_and_in_runs():
    lp = frames(["s", "i", "b", "a", "t"])
    assert fill_unreadable([None, ["b", "a", "t"]], lp, units, symbol)[0] == ["s", "i"]
    out = fill_unreadable([["s", "i"], None, None], lp, units, symbol)
    assert out[1] + out[2] == ["b", "a", "t"] and out[1] and out[2]  # a run shares what was heard
    out = fill_unreadable([["s", "i"], None, None], lp, units, symbol, weights=[2, 1, 2])
    assert out[1] == ["b"] and out[2] == ["a", "t"]


def test_fill_unreadable_silent_token_still_gets_a_sound():
    lp = frames(["b", "a", "t"])
    assert fill_unreadable([["b", "a", "t"], None], lp, units, symbol)[1] == ["ə"]


def test_pinyin():
    assert read_pinyin("zhong1") == ["ʈʂ", "ʊ", "ŋ"]
    assert read_pinyin("zhōng") == ["ʈʂ", "ʊ", "ŋ"]  # tone marks
    assert read_pinyin("shi4") == ["ʂ", "ɨ"]
    assert read_pinyin("si1") == ["s", "ɯ"]
    assert read_pinyin("xu1") == ["ɕ", "y"]  # u after j, q, x is ü
    assert read_pinyin("lü4") == read_pinyin("lv4") == read_pinyin("lǜ") == ["l", "y"]
    assert read_pinyin("yuan2") == ["ɥ", "œ", "n"]
    assert read_pinyin("gui4") == ["k", "w", "eɪ"]
    assert read_pinyin("bo1") == ["p", "w", "ɔ"]
    assert read_pinyin("huar1") == ["x", "w", "a", "ɻ"]
    assert read_pinyin("er2") == ["ɑɻ"]


def test_pinyin_rejects_other_text():
    assert read_pinyin("hello") is None
    assert read_pinyin("123") is None
    assert read_pinyin("") is None


def test_kana():
    assert read_kana("しんぶん") == ["ʃ", "i", "m", "b", "u", "ŋ"]  # ン follows the next sound
    assert read_kana("がっこう") == ["g", "a", "kk", "o", "u"]  # ッ doubles
    assert read_kana("きょう") == ["k", "j", "o", "u"]
    assert read_kana("コーヒー") == ["k", "o", "h", "i"]
    assert read_kana("コーヒー", keep_length=True) == ["k", "oː", "h", "iː"]
    assert read_kana("おかあさん") == ["o", "k", "a", "s", "a", "ŋ"]
    assert read_kana("ふじさん") == ["f", "u", "dʒ", "i", "s", "a", "ŋ"]
    assert read_kana("まっちゃ") == ["m", "a", "ttʃ", "a"]
    assert read_kana("あっ") == ["a", "ʔ"]
    assert read_kana("ティー") == ["t", "i"]


def test_kana_hiragana_katakana_and_half_width_agree():
    assert read_kana("がっこう") == read_kana("ガッコウ") == read_kana("ｶﾞｯｺｳ")


def test_kana_rejects_other_text():
    assert read_kana("hello") is None
    assert read_kana("学校") is None


def test_hangul_plain_words():
    assert read_hangul("동네") == ["t", "o̞", "ŋ", "n", "e̞"]
    assert read_hangul("그리고") == ["k", "ɯ", "ɾ", "i", "ɡ", "o̞"]  # stops are voiced between vowels


def test_hangul_closing_consonant_moves_onto_a_vowel():
    assert read_hangul("믿어") == ["m", "i", "d", "ʌ̹"]
    assert read_hangul("것이다") == ["k", "ʌ̹", "ɕʰ", "i", "d", "a̠"]
    assert read_hangul("같이") == ["k", "a̠", "t͡ɕʰ", "i"]


def test_hangul_sound_changes_between_blocks():
    assert read_hangul("국물") == ["k", "u", "ŋ", "m", "u", "ɭ"]  # stop turns nasal
    assert read_hangul("역시") == ["j", "ʌ̹", "k̚", "ɕ͈", "i"]  # tense after a stop
    assert read_hangul("덕호") == ["t", "ʌ̹", "kʰ", "o̞"]  # stop + h
    assert read_hangul("신라") == ["ɕʰ", "i", "ɭ", "ɭ", "a̠"]
    assert read_hangul("닭") == ["t", "a̠", "k̚"]  # two closing letters, one sound


def test_hangul_rejects_other_text():
    assert read_hangul("abc") is None
    assert read_hangul("한a") is None
    assert read_hangul("") is None


def test_vietnamese():
    assert read_vietnamese("người") == ["ŋ", "ɯ", "ə", "j"]
    assert read_vietnamese("quan") == ["k", "w", "a", "n"]
    assert read_vietnamese("được") == ["d", "ɯ", "ə", "k"]
    assert read_vietnamese("trong") == ["c", "ɔ", "ŋ͡m"]  # lips close after a rounded vowel
    assert read_vietnamese("xanh") == ["s", "ɛ", "ŋ"]
    assert read_vietnamese("hay") == ["h", "ă", "j"]
    assert read_vietnamese("lại") == ["l", "a", "j", "ʔ"]  # heavy tone
    assert read_vietnamese("gì") == ["z", "i"]


def test_vietnamese_rejects_other_text():
    assert read_vietnamese("hello") is None
    assert read_vietnamese("abc") is None
    assert read_vietnamese("") is None


def test_thai_written_vowels():
    assert read_thai("เขา") == ["kʰ", "a", "w"]
    assert read_thai("เรื่อง") == ["r", "ɯ", "a̯", "ŋ"]
    assert read_thai("โรงเรียน") == ["r", "o", "ŋ", "r", "i", "a̯", "n"]
    assert read_thai("ทำ") == ["tʰ", "a", "m"]
    assert read_thai("จะ") == ["t͡ɕ", "a", "ʔ"]  # short open vowel at the end of a word
    assert read_thai("ต้อง") == ["t", "ɔ", "ŋ"]


def test_thai_unwritten_vowels():
    assert read_thai("คน") == ["kʰ", "o", "n"]
    assert read_thai("ถนน") == ["tʰ", "a", "n", "o", "n"]
    assert read_thai("พวก") == ["pʰ", "u", "a̯", "k̚"]
    assert read_thai("ควร") == ["kʰ", "u", "a̯", "n"]


def test_thai_clusters_and_silent_letters():
    assert read_thai("ความ") == ["kʰ", "w", "a", "m"]
    assert read_thai("ตรง") == ["t", "r", "o", "ŋ"]
    assert read_thai("หน้า") == ["n", "a"]  # silent ห
    assert read_thai("จริง") == ["t͡ɕ", "i", "ŋ"]  # silent ร
    assert read_thai("รถยนต์") == ["r", "o", "t̚", "j", "o", "n"]  # cancelled letter


def test_thai_rejects_other_text():
    assert read_thai("abc") is None
    assert read_thai("๑๒๓") is None
    assert read_thai("") is None


def test_french_silent_endings():
    assert read_french("points") == ["p", "w", "ɛ̃"]
    assert read_french("toutes") == ["t", "u", "t"]
    assert read_french("prennent") == ["p", "ʁ", "ɛ", "n"]  # verb ending
    assert read_french("souvent") == ["s", "u", "v", "ɑ̃"]  # not a verb ending
    assert read_french("ouvriers") == ["u", "v", "ʁ", "i", "j", "e"]


def test_french_letter_groups():
    assert read_french("réservation") == ["ʁ", "e", "z", "ɛ", "ʁ", "v", "a", "s", "j", "ɔ̃"]
    assert read_french("simplement") == ["s", "ɛ̃", "p", "l", "ə", "m", "ɑ̃"]
    assert read_french("niçoise") == ["n", "i", "s", "w", "a", "z"]
    assert read_french("voyage") == ["v", "w", "a", "j", "a", "ʒ"]
    assert read_french("une") == ["y", "n"]  # no nasal vowel before another vowel
    assert read_french("l'origine") == ["l", "ɔ", "ʁ", "i", "ʒ", "i", "n"]


def test_french_rejects_other_text():
    assert read_french("123") is None
    assert read_french("") is None


def test_greek():
    assert read_greek("και") == ["c", "e"]  # k is soft before e and i
    assert read_greek("έχει") == ["e", "ç", "i"]
    assert read_greek("αυτής") == ["a", "f", "t", "i", "s"]
    assert read_greek("μπορούσε") == ["b", "o", "ɾ", "u", "s", "e"]
    assert read_greek("απέναντι") == ["a", "p", "e", "n", "a", "n", "d", "i"]
    assert read_greek("φεγγάρι") == ["f", "e", "ŋ", "ɡ", "a", "ɾ", "i"]
    assert read_greek("σαστισμένο") == ["s", "a", "s", "t", "i", "z", "m", "e", "n", "o"]


def test_greek_unstressed_i_softens():
    assert read_greek("μάτια") == ["m", "a", "t", "ç", "a"]
    assert read_greek("δουλειά") == ["ð", "u", "ʎ", "a"]
    assert read_greek("χέρια") == ["ç", "e", "ɾ", "ʝ", "a"]
    assert read_greek("σημασία") == ["s", "i", "m", "a", "s", "i", "a"]  # stressed: stays a vowel


def test_tamil():
    assert read_tamil("உலகம்") == ["ʔ", "ɯ", "l̪", "ʌ", "ɡ", "ʌ", "m"]  # k is voiced between vowels
    assert read_tamil("சட்டை") == ["s", "ʌ", "ʈ", "ʌ", "ɪ̯"]  # doubled letter said once
    assert read_tamil("இந்த") == ["ʔ", "ɨ", "n̪", "d̪", "a"]
    assert read_tamil("அற்றம்") == ["ʔ", "ʌ", "ʈ", "ɾ", "ʌ", "m"]
    assert read_tamil("கல்வி") == ["k", "ʌ", "l̪", "ʋ", "i"]


def test_greek_tamil_reject_other_text():
    assert read_greek("abc") is None
    assert read_tamil("abc") is None
    assert read_greek("") is None
    assert read_tamil("") is None


def test_spanish():
    assert read_spanish("tiempo") == ["t", "j", "e", "m", "p", "o"]
    assert read_spanish("jugabilidad") == ["x", "u", "ɣ", "a", "β", "i", "l", "i", "ð", "a", "ð"]
    assert read_spanish("llorando") == ["ʎ", "o", "ɾ", "a", "n", "d", "o"]
    assert read_spanish("rojos") == ["r", "o", "x", "o", "s"]
    assert read_spanish("mismo") == ["m", "i", "z", "m", "o"]
    assert read_spanish("creían") == ["k", "ɾ", "e", "i", "a", "n"]  # accented i stays a vowel
    assert read_spanish("coche") == ["k", "o", "t", "ʃ", "e"]


def test_russian_consonants():
    assert read_russian("без") == ["bʲ", "e", "s"]  # voiceless at the end of a word
    assert read_russian("также")[:3] == ["t", "ə", "ɡ"]  # k voiced before the next consonant
    assert read_russian("что") == ["ʂ", "t", "o"]
    assert read_russian("его") == ["j", "ɪ", "v", "ə"]
    assert read_russian("в") == ["v"]


def test_russian_stress():
    assert read_russian("ёлка") == ["j", "o", "ɫ", "k", "ə"]
    assert read_russian("молоко", stress=2) == ["m", "ə", "ɫ", "ɐ", "k", "o"]
    assert read_russian("молоко", reduce=False) == ["m", "o", "ɫ", "o", "k", "o"]


def test_spanish_russian_reject_other_text():
    assert read_spanish("привет") is None
    assert read_russian("hola") is None


def test_sounds_for_picks_the_reader():
    assert sounds_for(["une", "maison"], "fr") == [["y", "n"], ["m", "ɛ", "z", "ɔ̃"]]
    assert sounds_for(["người"], "vi") == [["ŋ", "ɯ", "ə", "j"]]
    assert sounds_for(["đi học"], "vi") == [["d", "i", "h", "ɔ", "k͡p"]]
    assert len(LANGUAGES) == 17


def test_sounds_for_marks_what_it_cannot_read():
    assert sounds_for(["une", "2024"], "fr") == [["y", "n"], None]
    with pytest.raises(ValueError):
        sounds_for(["hallo"], "de")


def test_sounds_for_japanese_with_kanji():
    assert sounds_for(["キョー", "ワ"], "ja") == [["k", "j", "o"], ["w", "a"]]  # kana alone needs no dictionary
    pytest.importorskip("pyopenjtalk")
    whole = sounds_for(["きのう教室に", "ハンカチを忘れました。"], "ja")
    cut = sounds_for(["きのう", "教室", "に", "ハンカチ", "を", "忘れ", "まし", "た"], "ja")
    assert cut[1] == ["k", "j", "o", "ʃ", "i", "ts", "u"] and cut[4] == ["o"]
    assert [s for w in whole for s in w] == [s for w in cut for s in w]  # the reading does not depend on how the words were cut
    assert sounds_for(["2024", "年"], "ja")[0]  # digits are read too


def test_sounds_for_mandarin_characters():
    pytest.importorskip("pypinyin")
    assert sounds_for(["你好", "世界"], "zh-CN") == [["n", "i", "x", "ɑʊ"], ["ʂ", "ɨ", "tɕ", "j", "ɛ"]]
    assert sounds_for(["你好", "abc"], "zh") [1] is None


def test_sounds_for_cantonese_characters():
    pytest.importorskip("pycantonese")
    assert sounds_for(["我", "知道"], "yue")[0] == ["ŋ", "ɔ"]


def test_share_cuts_a_run_by_weight():
    from ciada.text.choose import _share

    assert _share(list("abcdef"), [1, 1], "ə") == [list("abc"), list("def")]
    assert _share(list("abcdef"), [2, 1], "ə") == [list("abcd"), list("ef")]
    assert _share(list("ab"), [5, 1, 1], "ə") == [["a"], ["b"], ["ə"]]
    assert _share(list("abc"), [9, 1, 1], "ə") == [["a"], ["b"], ["c"]]
    assert _share([], [1], "ə") == [["ə"]]


def test_persian_and_hebrew_give_the_consonants_and_the_written_vowels():
    from ciada.text.arabic import read_arabic_script, read_hebrew

    assert read_arabic_script("ایران", "fa") == ["i", "r", "ɒ", "n"]  # a first alef only carries the vowel
    assert read_arabic_script("خانه", "fa") == ["x", "ɒ", "n", "e"]  # a last h-letter after a consonant is a vowel
    assert read_arabic_script("ښه", "ps") == ["ʂ", "a"]
    assert read_arabic_script("سنڌ", "sd") == ["s", "n", "dʱ"]
    assert read_hebrew("שלום") == ["ʃ", "l", "o", "m"]
    assert read_hebrew("בית") == ["b", "i", "t"]  # hard at the start of a word
    assert read_hebrew("צ׳יפס") == ["tʃ", "i", "f", "s"]
    assert read_hebrew("שָׁלוֹם") == ["ʃ", "a", "l", "o", "m"]  # vowel points are used when written
    assert read_hebrew("abc") is None


def test_arabic_written_with_its_vowel_marks_reads_long_vowels_once():
    from ciada.text.arabic import read_arabic_script

    assert read_arabic_script("كِتَاب") == ["k", "i", "t", "a", "b"]
    assert read_arabic_script("كَرِيمٌ") == ["k", "a", "r", "i", "m", "u", "n"]
    assert read_arabic_script("يَقُولُ") == ["j", "a", "q", "u", "l", "u"]
    assert read_arabic_script("الشَّمْس") == ["a", "ʃ", "ʃ", "a", "m", "s"]  # the l of the article is not said here
    assert read_arabic_script("حَسَنًا") == ["ħ", "a", "s", "a", "n", "a", "n"]


def test_french_links():
    words = "les amis et un petit homme vont à la ville en premier hier".split()
    said = OTHER_WAYS["fr"](words, sounds_for(words, "fr"))
    ends = {words[k]: ways[0][-1] for k, ways in said.items()}
    assert ends == {"les": "z", "amis": "z", "petit": "t", "vont": "t", "premier": "ʁ"}  # not "et un", not "un petit"
    assert all(ways[0][:-1] == sounds_for([words[k]], "fr")[0] for k, ways in said.items())


def test_prefer_changes_a_word_only_when_the_recording_has_it():
    words = [["m", "a", "l", "u"], ["t", "i"], ["a", "k", "i"], ["b", "u", "m", "a", "l"]]
    others = {1: [["t", "i", "s"]], 2: [["a", "k", "i", "t"]]}
    plain = frames([x for w in words for x in w])
    assert prefer(words, others, plain, units) == words
    linked = frames(["m", "a", "l", "u", "t", "i", "s", "a", "k", "i", "b", "u", "m", "a", "l"])
    assert prefer(words, others, linked, units) == [words[0], ["t", "i", "s"], *words[2:]]
    unsure = frames(["m", "a", "l", "u", "t", "i", "s", "a", "k", "i", "b", "u", "m", "a", "l"], each=1)
    unsure[12] = np.log(0.01)  # the s, about as likely as nothing at all: the usual way stays
    unsure[12, [0, ID["s"]]] = np.log(0.4), np.log(0.5)
    assert prefer(words, others, unsure, units) == words
    assert prefer(words, {}, plain, units) == words


def test_prefer_is_quick_far_into_a_long_recording():
    import time

    rng = np.random.default_rng(0)
    said = [SOUNDS[k] for k in rng.integers(0, 9, 12000)]
    said = [s for k, s in enumerate(said) if k == 0 or s != said[k - 1]]
    words = [said[i : i + 5] for i in range(0, len(said), 5)]
    others = {k: [w + ["b" if w[-1] != "b" else "t"]] for k, w in enumerate(words) if k % 10 == 5}
    begun = time.perf_counter()
    assert prefer(words, others, frames(said), units) == words
    assert time.perf_counter() - begun < 20


def test_kana_with_a_small_yu_after_fu():
    assert read_kana("フュージョン") == ["f", "j", "u", "dʒ", "o", "ŋ"]


@pytest.mark.parametrize(
    "language, word, sounds",
    [("sv", "och", "ɔ"), ("fil", "ng", "naŋ"), ("fil", "mga", "maŋa"), ("it", "c'è", "tʃe"), ("it", "c’era", "tʃera"), ("ca", "perquè", "perkɛ"), ("nl", "mogelijk", "moɣelək"),
     ("nl", "gelijk", "ɣəlɛik"), ("de", "Nation", "natsion"), ("fr", "football", "futbol"), ("fr", "poing", "pwɛ̃"), ("el", "ό,τι", "oti")],
)  # fmt: skip
def test_common_words(language, word, sounds):
    assert "".join(spell([word], language)[0]) == sounds


def test_english_reads_accented_letters_as_plain_ones():
    assert spell(["café", "jalapeño", "naïve"], "en") == spell(["cafe", "jalapeno", "naive"], "en")
    assert spell(["日"], "en")[0] != ["i"]


def test_marks_inside_a_word_do_not_stop_it_being_read():
    assert spell(["“영향”을", "서울·부산"], "ko") == spell(["영향을", "서울부산"], "ko")
    assert spell(["깁슨(Gibson)은"], "ko") == spell(["깁슨은"], "ko")  # the recording may still pick the one with the brackets read
    assert spell(["A씨"], "ko")[0][-1:] == spell(["씨"], "ko")[0][-1:]
    assert spell(["l'\"amour\"", "peut\u2011être"], "fr") == spell(["l'amour", "peut-être"], "fr")


def test_thai_repeat_sign():
    once = spell(["ต่าง"], "th")[0]
    assert spell(["ต่างๆ"], "th") == [once * 2] and spell(["ต่าง", "ๆ"], "th") == [once, once]


def test_punctuation_stays_with_its_word_where_no_spaces_are_written():
    from ciada.aligner import split

    assert split("他说：“你好。”我（也）好！", "zh") == ["他", "说：", "“你", "好。”", "我", "（也）", "好！"]
    assert split("气温-5度，3-5天，1/2，2024-05-01", "zh") == ["气", "温", "5", "度，", "3-5", "天，", "1/2，", "2024", "05", "01"]
    assert split("Beyoncé来了", "zh") == ["Beyoncé", "来", "了"]


def test_japanese_side_by_side():
    pytest.importorskip("pyopenjtalk")
    from ciada.aligner import split

    assert split("猫が好きです。", "ja") == ["猫", "が", "好き", "です。"]
    words = split("ビタミンC、ビタミンD、カルシウムが含まれる", "ja")
    assert words[:5] == ["ビタミン", "C、", "ビタミン", "D、", "カルシウム"]
    assert ["".join(s) for s in spell(words[:5], "ja")] == ["bitamiŋ", "ʃi", "bitamiŋ", "di", "karuʃiumu"]


@pytest.mark.parametrize(
    "language, words, said",
    [("en", ["$5M"], "five million dollars"), ("en", ["$0.99"], "ninety nine cents"), ("en", ["2½"], "two and half"), ("en", ["10²"], "ten squared"), ("en", ["Dec.", "24"], "december twenty fourth"),
     ("en", ["Q&A"], "q and a"), ("fr", ["1", "234,56"], "mille deux cent trente quatre virgule cinq six"), ("es", ["1º"], "primero"), ("es", ["3ª"], "tercera"), ("fr", ["Mme"], "madame"),
     ("pt", ["R$", "5", "milhões"], "cinco milhões de reais")],
)  # fmt: skip
def test_numbers_as_they_are_said(language, words, said):
    if said == "q and a":
        assert spell(words, language)[0][:2] == ["k", "j"]
        return
    flat = lambda rows: [s for w in rows for s in w]
    assert flat(spell(words, language)) == flat(spell(said.split(), language))


def test_korean_phone_number_is_read_digit_by_digit():
    from ciada.text import numbers

    assert "일이삼사" in numbers.readings(["010-1234-5678"], "ko")[0][0][0]


def test_a_number_in_digits_does_not_take_a_later_number_word():
    pytest.importorskip("pyopenjtalk")
    from ciada.aligner import split

    words = split("10時に東京駅で十分待ちました。", "ja")
    sounds = dict(zip(words, spell(words, "ja")))
    assert all(sounds.values()) and sounds["時"][-1] == "i" and len(sounds["10"]) <= 3 < len(sounds["十分"])


def test_letters_taken_apart_read_like_whole_ones():
    for code, word in (("ko", "한국어"), ("fr", "été"), ("vi", "tiếng"), ("de", "schön")):
        assert spell([unicodedata.normalize("NFD", word)], code) == spell([word], code) != [None]


def test_the_two_turkish_letters_i_in_capitals():
    for code in ("tr", "az"):
        assert spell(["IRAK", "İZ"], code) == spell(["ırak", "iz"], code)
    assert spell(["IRAK"], "tr") != spell(["İRAK"], "tr")


def joined(words, language):
    return ["".join(s) if s else None for s in spell(words, language)]


def test_an_accented_e_is_said_in_english():
    for word in ("résumé", "fiancé", "cliché", "Beyoncé", "exposé", "fiancée"):
        assert joined([word], "en")[0].endswith("eɪ"), word
    assert "keɪm" in joined(["Pokémon"], "en")[0]
    assert joined(["resume"], "en") != joined(["résumé"], "en")


def test_am_is_a_word_and_after_a_number_two_letters():
    assert joined(["I", "am", "here"], "en")[1] == "æm"
    assert joined(["7", "am"], "en")[1] == joined(["7", "a.m."], "en")[1] == "eɪɛm"


def test_a_number_without_number_words_is_left_to_the_recording():
    from ciada.text import simple

    for language, word in (("bg", "16-ти"), ("hr", "1930-ih"), ("be", "1980-х"), ("fil", "ika-18"), ("hr", "COVID-19"), ("sq", "२०")):
        assert spell([word], language) == [None], word
    assert simple.read_any("nda³") and not simple.counts("nda³") and simple.counts("3")
    toned = spell(["nda3", "yo2o", "ku1"], "mix")  # numbers for the tones
    assert all(toned) and toned == spell(["nda", "yoo", "ku"], "mix")
    assert spell(["win32", "nda", "yoo"], "mix")[0] is None


def test_japanese_loses_no_letters():
    for text, parts in {
        "無料Wi-Fiがあります": ["Wi-Fi"], "髙橋さん": ["髙橋"], "CD-ROMを買う": ["CD", "ROM"], "200万人がいる": ["200万"], "1億2000万円": ["1億2000万"], "約2.5倍": ["2.5"], "ノート": ["ノート"],
    }.items():  # fmt: skip
        from ciada.aligner import split

        words = split(text, "ja")
        assert "".join(words).replace("-", "") == text.replace("-", "") and all(any(p in w for w in words) for p in parts), (text, words)
        assert all(spell(words, "ja")), (text, words)


def test_korean_quotes_of_every_kind_are_read_through():
    want = joined(["남동생은"], "ko")
    for word in ("'남동생'은", "‘남동생’은", "“남동생”은", '"남동생"은'):
        assert joined([word], "ko") == want, word


def test_letters_typed_as_two_characters_or_seldom_seen():
    assert joined(["ท\u0e4d\u0e32"], "th") == joined(["ท\u0e33"], "th")
    assert joined(["น\u0e49\u0e4d\u0e32"], "th") == joined(["น\u0e4d\u0e49\u0e32"], "th") == joined(["น\u0e49\u0e33"], "th")
    assert joined(["ƴan", "ʼyanci"], "ha") == ["jan", "jantʃi"]
    assert joined(["ł", "đ", "þ"], "sq") == ["l", "d", "θ"]
    assert joined(["G7", "F-16"], "el")[0].startswith("dʒi") and joined(["F-16"], "el")[0].startswith("ɛf")


def test_german_prefixes_and_ch():
    assert joined(["gehört", "Behörden", "Angebot", "nächste", "wächst", "sechste", "gehen"], "de") == ["gəhørt", "bəhørdən", "angəbot", "nɛxstə", "vɛkst", "zɛkstə", "geːən"]


def test_a_run_of_latin_letters_stays_one_word_in_japanese():
    pytest.importorskip("pyopenjtalk")
    from ciada.aligner import split

    for text, unit, said in [("柄は5 mm（1/5インチ）以上の深さが必要であり、寒冷地では十分に柔らかい素材が必要です。", "mm", "ミリメートル"), ("暴風雨は、カーボベルデ諸島の西約645マイル(1040 km)の位置まで来ているが、上陸はしない。", "km)", "キロメートル"), ("中判フィルムカメラの中には、6×6 cm、より正確には56×56 mmのネガを使用しているものがある。", "cm、", "センチメートル")]:
        words = split(text, "ja")
        assert unit in words
        assert spell(words, "ja")[words.index(unit)] == read_kana(said)


def test_a_long_japanese_text_is_read_like_its_parts():
    pytest.importorskip("pyopenjtalk")
    from ciada.aligner import split

    part = "これは長い文です。明日も行きます。"
    for end in ("", "、"):  # with and without places to cut it at
        words = split((part * 600).replace("。", end or "。"), "ja")
        assert len(words) > 3000 and "".join(words).count("明日") == 600
    assert split(part * 600, "ja") == split(part, "ja") * 600


def test_a_long_vowel_written_as_a_word_of_its_own():
    pytest.importorskip("pyopenjtalk")
    from ciada.aligner import split

    words = split("行きましょう。", "ja")
    assert [s for w in spell(words, "ja") for s in w][-1] == "o"


def test_typed_in_two_characters_thai_is_cut_the_same():
    pytest.importorskip("pythainlp")
    from ciada.aligner import split

    assert split("ก\u0e4d\u0e32หนดให้น\u0e49\u0e4d\u0e32", "th") == split("กำหนดให้น้ำ", "th")


def test_german_participles_and_nouns_with_a_prefix():
    joined_ = dict(zip(("angeschlossen", "angestellt", "angesehen", "Gehirn", "geheim", "gehen"), joined(["angeschlossen", "angestellt", "angesehen", "Gehirn", "geheim", "gehen"], "de")))
    assert "ʃl" in joined_["angeschlossen"] and "ʃt" in joined_["angestellt"] and "əz" in joined_["angesehen"]
    assert "h" in joined_["Gehirn"] and "h" in joined_["geheim"] and "h" not in joined_["gehen"]


def test_turkish_names_with_an_i_from_elsewhere():
    assert spell(["India", "Internet"], "tr") == spell(["india", "internet"], "tr")
    assert spell(["Irak", "Isparta", "Işık", "Iğdır"], "tr") == spell(["ırak", "ısparta", "ışık", "ığdır"], "tr")


def test_turkish_initials_can_be_said_either_way():
    from ciada.aligner import _open

    ways = _open(["Dün", "FIFA", "HIV'den", "Irak"], "tr")[1]
    assert set(ways) == {1, 2, 3} and ways[3][0][0][0] == "ɯ"  # Istanbul and Instagram are often typed so too
    assert ["f", "i", "f", "a"] in ways[1][0] and ["f", "ɯ", "f", "a"] in ways[1][0]


@pytest.mark.parametrize("mark", ["’", "ʼ", "´", "`", "′"])
def test_any_apostrophe_will_do(mark):
    for words, code in [(["L'été", "qu'il", "l'URSS"], "fr"), (["dell'arte", "l'acqua"], "it"), (["don't", "it's"], "en")]:
        assert spell([w.replace("'", mark) for w in words], code) == spell(words, code)


def test_an_item_of_several_words_is_read_word_by_word():
    for lang, item in (("es", "buenos días"), ("ru", "добрый день"), ("ko", "안녕 하세요"), ("fr", "tout à fait"), ("en", "New York"), ("hy", "բարի լույս")):
        whole, parts = spell([item], lang)[0], spell(item.split(), lang)
        assert whole and whole == [x for p in parts for x in p], lang
    sounds, ways = _open(["unos 50 km", "hola"], "es")
    assert sounds[0] and 0 in ways and [x for p in ways[0] for x in p[0]] == sounds[0]
