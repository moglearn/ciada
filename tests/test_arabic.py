"""Arabic: the ways its spelling leaves open, and the recording picking one. The "recordings" here are made up rows of unit scores."""

import numpy as np

from ciada.sounds import units
from ciada.text import arabic_words
from ciada.text.arabic import read_arabic_script
from ciada.text.lattice import Lattice


def said(sounds, sure=12.0):
    """Rows of a recording in which these sounds are heard, a blank after each."""
    rows = []
    for s in sounds:
        for u in units(s):
            rows += [u, 0]
    out = np.zeros((len(rows) + 1, 127), np.float32)
    out[np.arange(len(rows)), rows] = sure
    out[-1, 0] = sure
    return out


def read(text, sounds):
    words = text.split()
    got = arabic_words.by_ear(words, [read_arabic_script(w) for w in words], said(sounds), units)
    return " ".join("".join(w) for w in got)


def spell(text):
    return arabic_words._parse(text.replace(" ", ""))[0]


def test_lattice_takes_the_way_that_was_said_and_minds_the_costs():
    g = Lattice()
    a, b = g.node(), g.node()
    g.arc(0, a, "k", 0.0, 1)
    g.arc(a, b, "a", 0.0, 2)
    g.arc(a, b, "i", 0.0, 2)
    g.arc(a, b, None, 0.0, 2)
    assert g.best(said("ki"), units, b) == [("k", 1), ("i", 2)]
    assert g.best(said("k"), units, b) == [("k", 1)]
    assert g.best(said("ki")[:1], units, b) == [("k", 1)]
    g = Lattice()
    a = g.node()
    g.arc(0, a, "k", 100.0)
    g.arc(0, a, "t", 0.0)
    assert g.best(said("k"), units, a) == [("t", None)]


def test_lattice_too_short_a_recording():
    g = Lattice()
    n = 0
    for s in "katab":
        m = g.node()
        g.arc(n, m, s)
        n = m
    assert g.best(said("k"), units, n) is None
    words = ["كتب"]
    assert arabic_words.by_ear(words, [["k", "t", "b"]], said("k")[:1], units) == [["k", "t", "b"]]


def test_a_word_takes_the_vowels_that_were_said():
    assert read("مكتوب", spell("maktub")) == "maktub"
    assert read("مكتب", spell("muktib")) == "muktib"


def test_glides_and_diphthongs():
    assert read("زيتون", spell("zajtun")) == "zajtun"
    assert read("موعد", spell("mawʕid")) == "mawʕid"


def test_article_takes_the_sun_letter_and_loses_its_vowel():
    assert read("الشمس", spell("aʃʃams")) == "aʃʃams"
    assert read("في البيت", spell("filbajt")) == "fi albajt"  # the reading keeps the article's vowel
    assert read("القمر", spell("alqamar")) == "alqamar"


def test_endings_are_there_when_they_are_said():
    assert read("كيف كان", spell("kajfakan")) == "kajfa kan"
    assert read("كيف كان", spell("kajfkan")) == "kajf kan"
    assert read("كتابه كبير", spell("kitabuhukabir")) == "kitabuhu kabir"


def test_a_vowel_before_the_article_goes_by_whether_the_speaker_says_endings():
    assert read("كيف كان من الناس", spell("kajfakanaminannas")) == "kajfa kana mina annas"
    assert read("كيف كان من الناس", spell("kajfkanminannas")) == "kajf kan min annas"


def test_a_table_word_may_be_said_in_a_way_the_table_does_not_have():
    assert read("أو لا", spell("ʔawla")) == "ʔaw la"
    assert read("أو لا", spell("ʔula")) == "ʔu la"


def test_words_with_vowel_marks_keep_them():
    assert read("كَتَبَ", spell("kataba")) == "kataba"
    assert read("الْأَمْرُ", spell("alʔamuru")) == "alʔamru"  # all marks written: no vowel is put in
    assert read("شكراً جزيلاً", spell("ʃukrandʒazilan")) == "ʃukran dʒazilan"


def test_and_before_a_word():
    assert read("وقال رجل", spell("waqalaradʒul")) == "waqala radʒul"


def test_sounds_that_do_not_come_from_the_letters_are_kept():
    got = arabic_words.by_ear(["5", "في"], [list("xamsa"), list("fi")], said(spell("xamsafi")), units)
    assert got == [list("xamsa"), list("fi")]


def test_a_number_still_takes_its_short_vowels():
    assert arabic_words.by_ear(["5"], [list("xmsa")], said(spell("xamsa")), units) == [list("xamsa")]


def test_urdu_common_words_and_opening_letters():
    ur = lambda w: "".join(read_arabic_script(w, "ur"))
    assert [ur(w) for w in ("کہ", "وہ", "اور", "ایک", "میں", "نہیں")] == ["ke", "wo", "or", "ek", "me", "nahi"]
    assert [ur(w) for w in ("ایسی", "آدمی", "عمل", "موقع", "کتابیں", "کوئی")] == ["esi", "admi", "aml", "moqa", "ktabe", "koi"]
    assert read_arabic_script("ایک", "fa") != ["e", "k"]  # Urdu only


def test_the_table_can_be_read():
    for word, ways in arabic_words._tables()[0].items():
        assert read_arabic_script(word), word
        for sounds, endings in ways:
            assert sounds and all(units(s) for s in sounds) and all(e in "aiu" for e in endings), word
