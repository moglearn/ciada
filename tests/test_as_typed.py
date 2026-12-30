"""The same words however they are typed: capitals, apostrophes, joints, marks of subtitles, a letter of another alphabet."""

import sys

import pytest

import ciada
from ciada import aligner


def ways(text, language):
    """Every way in which the words can be said, as strings of sounds."""
    words = text.split()
    sounds, more = aligner._open(words, language)
    return [{"".join(s)} if k not in more else {"".join(sum(w, [])) for w in _mixed(more[k])} for k, s in enumerate(sounds)]


def _mixed(parts):
    out = [[]]
    for part in parts:
        out = [a + [b] for a in out for b in part]
    return out


def read(text, language):
    return ["".join(s or ["-"]) for s in ciada.spell(text.split(), language)] if hasattr(ciada, "spell") else ["".join(s or ["-"]) for s in aligner.spell(text.split(), language)]


@pytest.mark.parametrize(
    "language, text",
    [("fr", "Il a dit C'EST FINI"), ("fr", "l'ARBRE d'ICI"), ("it", "L'ALTRO un'ALTRA C'ERA"), ("fr", "il EST ici"), ("de", "das IST gut UND neu"), ("es", "NO es ESO")],
)
def test_words_in_capitals_can_always_be_said_as_words(language, text):
    for small, large in zip(ways(text.lower(), language), ways(text, language)):
        assert small & large, (text, small, large)


def test_initials_stay_initials():
    assert ways("l'URSS", "fr")[0] >= {"lyɛʁɛsɛs"} and ways("dell'FBI", "it")[0] >= {"delefebii"}
    assert ways("U.S.", "en")[0] == {"juɛs"}


def test_capital_i_in_turkish():
    said = ways("Instagram Irak İzmir", "tr")
    assert any(w.startswith("in") for w in said[0]) and any(w.startswith("ɯr") for w in said[1]) and all(w.startswith("i") for w in said[2])


@pytest.mark.parametrize(
    "language, forms",
    [("sw", "ng'ombe ng’ombe ngʼombe"), ("uz", "g'alaba g’alaba gʻalaba"), ("uk", "п'ять п’ять пʼять"), ("tr", "FIFA'nın FIFA’nın FIFAʼnın"), ("cy", "i'r i’r iʼr"), ("en", "don't don’t donʼt"), ("fa", "می‌خواهم میخواهم")],
)
def test_one_word_typed_in_several_ways(language, forms):
    assert len(set(read(forms, language))) == 1 and "-" not in read(forms, language)


def test_a_letter_that_stands_alone():
    """Only where the script is another one is it surely an English name; a Cyrillic text holds its own letters typed as Latin ones."""
    assert read("H", "fr") == ["-"]
    assert read("він i вона", "uk")[1] == "i" and read("той c нея", "bg")[1] == "s"
    assert read("G", "hi") == ["dʒi"]


def test_marks_of_subtitles_are_not_read():
    assert ciada.aligner.split("<i>Hello</i> there, {\\an8}<font color=\"#fff\">you</font>") == ["Hello", "there,", "you"]
    assert read("<i>Hello</i>", "en") == read("Hello", "en")
    assert ciada.aligner.split("if a<b and c>d") == ["if", "a<b", "and", "c>d"]


def test_german_words_with_gehen():
    for word, sounds in {"eingehen": "aɪngeːən", "angeht": "angeːt", "angehört": "angəhørt", "eingehalten": "aɪngəhaltən"}.items():
        assert read(word, "de") == [sounds]


def test_accent_after_a_consonant():
    assert "l" in read("soufflé", "en")[0] and read("café", "en")[0].endswith("feɪ")


def test_dot_of_an_address():
    assert any("krɔpka" in w for w in ways("google.com", "pl")[0]) and not any("pʒɛtɕinɛk" in w for w in ways("google.com", "pl")[0])


def test_a_word_in_another_script_needs_no_other_package(monkeypatch):
    """Without uroman it takes the sounds heard in its place."""
    monkeypatch.setitem(sys.modules, "uroman", None)
    monkeypatch.setattr("ciada.text.simple._ROMANIZER", [])
    assert read("Hello Привет world", "en")[1] == "-" and read("Hello world", "en") == [read("Hello Привет world", "en")[k] for k in (0, 2)]
