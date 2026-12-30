"""Numbers, dates, prices, initials and short forms: what they can be read as, and how the recording picks."""

import itertools

import numpy as np
import pytest

from ciada import aligner
from ciada.sounds import units as sound_units
from ciada.text import ctc_log_prob, fill_unreadable, numbers, settle
from ciada.text.choose import _say_which

SOUNDS = ["b", "t", "k", "l", "m", "a", "i", "u", "s"]
ID = {s: i + 1 for i, s in enumerate(SOUNDS)}
units = lambda s: [ID[s]]
symbol = lambda u: SOUNDS[u - 1] if 1 <= u <= len(SOUNDS) else None


def frames(sounds, sure=0.9, quiet=()):
    """Three rows a sound, one of silence after each; for the positions in `quiet` silence wins and the sound is second."""
    rows = []
    for k, s in enumerate(sounds):
        row = np.full(len(SOUNDS) + 1, (1 - sure) / len(SOUNDS))
        row[ID[s]] = sure
        if k in quiet:
            row[0], row[ID[s]] = 0.85, 0.1
        still = np.full(len(SOUNDS) + 1, (1 - sure) / len(SOUNDS))
        still[0] = sure
        rows += [row, row, row, still]
    m = np.array(rows)
    return np.log(m / m.sum(1, keepdims=True))


def ways_of(text, language):
    return numbers.readings(text.split(), language)


def ways(text, language):
    """Token -> the ways it can be read, its parts joined."""
    words = text.split()
    return {words[k]: [" ".join(" ".join(w).split()) for w in itertools.product(*parts)] for k, parts in numbers.readings(words, language).items()}


@pytest.mark.parametrize(
    "language, n, said",
    [
        ("en", 1996, "one thousand nine hundred and ninety six"), ("de", 21, "ein und zwanzig"), ("fr", 96, "quatre vingt seize"), ("fr", 80, "quatre vingt"),
        ("es", 1922, "mil novecientos veintidós"), ("it", 28, "ventotto"), ("pt", 147, "cento e quarenta e sete"), ("ru", 2000, "две тысячи"),
        ("zh", 105, "一百零五"), ("ko", 1996, "천구백구십육"), ("nl", 45, "vijf en veertig"), ("tr", 1000, "bin"), ("vi", 25, "hai mươi lăm"), ("id", 11, "sebelas"), ("sv", 32, "trettio två"),
    ],
)  # fmt: skip
def test_count(language, n, said):
    assert said in numbers.count(n, language)


def test_every_number_can_be_counted():
    for language in numbers.LANGUAGES:
        for n in [*range(0, 130), 999, 1000, 1001, 2026, 10000, 123456, 1000000, 2500000]:
            said = numbers.count(n, language)
            assert said and all(w and not any(c.isdigit() for c in w) for w in said), (language, n)


@pytest.mark.parametrize(
    "language, text, token, said",
    [
        ("en", "in 2026 we", "2026", ["twenty twenty six", "two thousand twenty six", "two thousand and twenty six"]),
        ("en", "it cost $3.50 then", "$3.50", ["three dollars fifty", "three dollars and fifty cents"]),
        ("en", "about 25% of", "25%", ["twenty five percent"]),
        ("en", "at 10:30 sharp", "10:30", ["ten thirty"]),
        ("en", "the 21st century", "21st", ["twenty first"]),
        ("en", "the 1990s were", "1990s", ["nineteen nineties"]),
        ("en", "on May 5 we", "5", ["fifth", "five"]),
        ("en", "Dr. Lee", "Dr.", ["doctor"]),
        ("en", "Marks & Spencer", "&", ["and"]),
        ("es", "son las 11:20 ya", "11:20", ["once y veinte", "once veinte"]),
        ("es", "el siglo XVIII fue", "XVIII", ["dieciocho"]),
        ("fr", "le 1er juillet", "1er", ["premier"]),
        ("de", "am 5. Mai", "5.", ["fünften"]),
        ("it", "nel XIX secolo", "XIX", ["diciannovesimo"]),
        ("pt", "50 km/h agora", "km/h", ["quilômetros por hora"]),
        ("ru", "в 1995 году", "1995", ["тысяча девятьсот девяносто пятом"]),
        ("zh", "增长 25% 了", "25%", ["百分之二十五"]),
        ("ko", "오후 3시에", "3시에", ["세시에"]),
        ("tr", "yaklaşık %50 daha", "%50", ["yüzde elli"]),
        ("ro", "are 5 km2 acum", "km2", ["kilometri pătrați"]),
        ("th", "มี 5 km2 นะ", "km2", ["ตาราง กิโลเมตร"]),
        ("en", "it is $80.13 km away", "$80.13", ["eighty dollars thirteen cents"]),
        ("en", "a -2.5 °C day", "-2.5", ["minus two point five"]),
        ("en", "they made $3.55bn last year", "$3.55bn", ["three point five five billion dollars"]),
        ("en", "made $1.25 million there", "$1.25", ["one point two five"]),
        ("en", "made $1.25 million there", "million", ["million dollars"]),
        ("en", "take 3/4 cup", "3/4", ["three quarters"]),
        ("pt", "custou R$1,25 milhão ontem", "milhão", ["milhão de reais"]),
        ("pt", "custa R$ 50 hoje", "50", ["reais"]),
        ("it", "sono 101000 persone", "101000", ["cento uno mila"]),
    ],
)  # fmt: skip
def test_readings(language, text, token, said):
    found = ways(text, language)[token]
    assert all(s in found for s in said), found


def test_every_part_stays_with_the_token_it_is_written_in():
    said = numbers.readings("it made $5 million there".split(), "en")
    assert sorted(said) == [2, 3] and said[2][0][0] == "five" and said[3][0][0] == "million" and "dollars" in said[3][1]
    said = numbers.readings("um 8:46 Uhr kam".split(), "de")
    assert sorted(said) == [1, 2] and said[1][0][0] == "acht" and said[2][1][0] == "sechs und vierzig"
    said = numbers.readings("5 000 000 de".split(), "es")
    assert sorted(said) == [0, 1, 2]


def test_ordinary_words_are_left_alone():
    assert 2 not in ways_of("in $100 bills today", "en") and 2 in ways_of("in $100 million today", "en")
    for language, text in {"en": "He said no, but I am in it with us. A mix of civil things.", "es": "No sé si él lo vio y se fue a la isla", "fr": "Il y a un chat dans la rue", "de": "Er ist im Haus, und sie kam mit", "ru": "Он в доме и с ней"}.items():
        assert numbers.readings(text.split(), language) == {}, language
    line = "THIS WHOLE LINE IS IN CAPITALS FOR US".split()
    assert all(ways[0][0] == line[k].lower() for k, ways in numbers.readings(line, "en").items())
    assert numbers.readings(["2026"], "xx") == {}


def test_text_split_keeps_signs_that_are_said():
    assert aligner.split("un 25 % de", "es") == ["un", "25", "%", "de"]
    assert aligner.split("un - de %", "es") == ["un", "de"]
    assert aligner.split("在1996年，有25%的人", "zh")== ["在", "1996", "年，", "有", "25%", "的", "人"]


def test_spell_reads_numbers_and_initials():
    said = aligner.spell(["2", "TV", "km"], "es")
    assert said[0] == aligner.spell(["dos"], "es")[0] and said[1] and None not in said
    assert aligner.spell(["$5"], "en")[0] == [s for w in aligner.spell(["five", "dollars"], "en") for s in w]


@pytest.mark.parametrize("token, choices", [("x", (["b", "a"], ["t", "i", "k"])), ("y", (["t", "i", "k"], ["b", "a"]))])
def test_the_recording_picks(token, choices):
    lp = frames(["m", "a", "l", "u", "t", "i", "k", "s", "u", "m", "i"])
    words = [["m", "a", "l", "u"], list(choices[0]), ["s", "u", "m", "i"]]
    assert settle(words, {1: [[list(c) for c in choices]]}, lp, units) == [["m", "a", "l", "u"], ["t", "i", "k"], ["s", "u", "m", "i"]]


def test_the_recording_picks_part_by_part_and_may_leave_one_out():
    lp = frames(["m", "a", "l", "u", "t", "i", "s", "u", "m", "i"])
    words = [["m", "a", "l", "u"], ["t", "i", "k", "a"], ["s", "u", "m", "i"]]
    parts = [[["b", "a"], ["t", "i"]], [["k", "a"], []]]
    assert settle(words, {1: parts}, lp, units)[1] == ["t", "i"]


def test_a_quiet_number_is_not_taken_for_its_shortest_reading():
    said = ["m", "a", "l", "u", "t", "i", "k", "a", "b", "u", "s", "u", "m", "i"]
    lp = frames(said, quiet=range(4, 10))
    words = [["m", "a", "l", "u"], ["t", "u"], ["s", "u", "m", "i"]]
    assert settle(words, {1: [[["t", "u"], ["t", "i", "k", "a", "b", "u"]]]}, lp, units)[1] == ["t", "i", "k", "a", "b", "u"]
    assert fill_unreadable([words[0], None, words[2]], lp, units, symbol)[1] == ["t", "i", "k", "a", "b", "u"]


def test_a_token_with_nothing_said_shares_with_its_neighbor():
    lp = frames(["m", "a", "l", "u", "t", "i", "k", "a"])
    out = settle([["m", "a", "l", "u"], ["t", "i", "k", "a"], []], {2: [[[]]]}, lp, units)
    assert out == [["m", "a", "l", "u"], ["t", "i"], ["k", "a"]]


def test_say_which_finds_the_best_of_all_combinations():
    rng = np.random.default_rng(1)
    for _ in range(40):
        segments = [[list(rng.integers(1, 4, rng.integers(1, 4)) + 3 * p) for _ in range(rng.integers(1, 4))] for p in range(3)]
        lp = np.log(rng.dirichlet(np.ones(10) * 0.4, 26))
        taken, rows, total = _say_which(lp, segments)

        def best_path(ids):
            ext = [0] + [x for u in ids for x in (u, 0)]
            a = np.full(len(ext), -1e9)
            a[:2] = lp[0, ext[:2]]
            for t in range(1, len(lp)):
                b = a.copy()
                b[1:] = np.maximum(b[1:], a[:-1])
                for j in range(3, len(ext), 2):
                    if ext[j] != ext[j - 2]:
                        b[j] = max(b[j], a[j - 2])
                a = b + lp[t, ext]
            return a[-2:].max()

        best = max(best_path([u for s in c for u in s]) for c in itertools.product(*segments))
        mine = best_path([u for w, s in zip(taken, segments) for u in s[w]])
        assert abs(total - best) < 1e-2 and abs(mine - best) < 1e-2
        assert all(a <= b for a, b in rows) and all(rows[k][1] <= rows[k + 1][0] for k in range(2))


def test_fill_unreadable_far_into_a_long_recording_is_quick():
    import time

    rng = np.random.default_rng(0)
    said = [SOUNDS[k] for k in rng.integers(0, 9, 12000)]
    said = [s for k, s in enumerate(said) if k == 0 or s != said[k - 1]]
    lp = frames(said)
    words = [said[i : i + 5] for i in range(0, len(said), 5)]
    hidden = [None if i % 200 == 100 else w for i, w in enumerate(words)]
    begun = time.perf_counter()
    out = fill_unreadable(hidden, lp, units, symbol)
    assert time.perf_counter() - begun < 20
    assert np.mean([out[i] == words[i] for i in range(100, len(words), 200)]) > 0.8


def test_compounds_and_foreign_names_are_read_part_by_part():
    say = lambda w, code: "".join(aligner.spell([w], code)[0])
    assert say("winner-takes-all", "en") == say("winner", "en") + say("takes", "en") + say("all", "en")
    assert say("e/ou", "pt") == say("e", "pt") + say("ou", "pt")
    assert say("d’eau/marécages", "fr").startswith("do")
    for code in ("ru", "ko", "lo"):  # Latin letters in another script are read both ways, for the recording to pick
        assert ["".join(w) for w in aligner._open(["Haiti"], code)[1][0][0]] == ["haiti", say("haiti", "en")]
    assert not aligner._open(["la", "casa"], "es")[1]
    assert say("Québec", "es") == say("Quebec", "es")


def test_reading_faults_found_against_recordings():
    say = lambda w, code: "".join(aligner.spell([w], code)[0])
    assert [say(w, "fr") for w in ("millions", "villes", "famille", "archéologie", "marché", "échoué")] == ["miljɔ̃", "vil", "famij", "aʁkeɔlɔʒi", "maʁʃe", "eʃwe"]
    assert say("d'aujourd'hui", "fr") == "d" + say("aujourd'hui", "fr")
    assert [say(w, "pt") for w in ("é", "você", "após", "também", "e", "que")] == ["ɛ", "vose", "apɔs", "tambẽ", "i", "ki"]  # an accented ending is not the weak one
    assert [say(w, "th") for w in ("หก", "ตลาด", "ความสามารถ", "ชาติ", "หา")] == ["hok̚", "talat̚", "kʰwamsamat̚", "t͡ɕʰat̚", "ha"]
    assert [say(w, "ru") for w in ("что", "чтобы", "солнце", "сегодня")] == ["ʂto", "ʂtəbɨ", "sənt͡se", say("севодня", "ru")]
    assert say("México", "es") == "mexiko" and say("examen", "es") == "eksamen"


def test_languages_with_counting_rules_only():
    say = lambda t, code: [w and "".join(w) for w in aligner.spell(aligner.split(t, code), code)]
    assert aligner.split("ลด 25% ใน 2 วัน", "th") == ["ลด", "25", "%", "ใน", "2", "วัน"]
    for code in numbers.LANGUAGES:
        for t in ("1996", "25%", "10:30", "3,5", "21", "0", "5 km", "2-3", "15:00", "5°C"):
            assert all(say(t, code)), (code, t)


def test_sounds_of_the_readings_are_known_to_the_model():
    for language, text in {"en": "$3.50 25% 10:30 km/h", "de": "8:46 Uhr 25% USA", "ko": "3시 25%", "zh": "25%"}.items():
        for w in aligner.spell(text.split(), language):
            assert w and all(sound_units(s) for s in w)
    assert ctc_log_prob(frames(["b"]), [ID["b"]]) < 0


def first(text, language):
    """Each token with the likeliest way to say it."""
    words = text.split()
    ways = numbers.readings(words, language)
    return [ways[k][0][0] if k in ways else w for k, w in enumerate(words)]


def test_initials_in_a_passage_of_capitals_can_be_spelled():
    for language, text, name in (("de", "DIE SPD UND DIE CDU SAGEN", "SPD"), ("fr", "LA SNCF ET LE TGV SONT EN GRÈVE", "TGV"), ("en", "THE FBI AND THE US SAID SO", "FBI")):
        words = text.split()
        ways = numbers.readings(words, language)
        spelled = ways[words.index(name)][0]
        assert any(len(w.split()) == len(name) for w in spelled), (name, spelled)
        for k, w in enumerate(words):  # an ordinary word stays one in the first place, with its spelling well behind it
            if k in ways and w.lower() in ("die", "la", "et", "le", "en", "and", "the", "so", "said"):
                assert ways[k][0][:5] == [w.lower()] * 5, w
    ways = numbers.readings("EL SIGLO XXI ES NUEVO".split(), "es")
    assert "veintiuno" in ways[2][0]


def test_footnotes_are_not_said():
    for text, k in (("in the city.[1] Then", 2), ("in the city¹ then", 2), ("the end.[12][13]", 1), ("In May.[4]", 1)):
        assert "" == numbers.readings(text.split(), "en")[k][-1][0], text
    assert "" not in numbers.readings("ten m² of".split(), "en").get(1, [["m"]])[-1][:1]


def test_a_unit_of_money_belongs_to_the_number_before_it_when_it_has_one():
    ways = numbers.readings("kostar 100 kr 3 dagar".split(), "sv")
    assert ways[1][0][0] == "hundra" and ways[2][0][0].startswith("kr") and ways[3][0][0] == "tre"
    ways = numbers.readings("custa R$ 3,50 hoje".split(), "pt")
    assert ways[1][0][0] == "três" and ways[2][0][0] == "reais" and any("cinquenta" in w for w in ways[2][1])


def test_dates_addresses_and_names_with_a_slash():
    ways = numbers.readings("am 24.12. kommt".split(), "de")[1][0]
    assert ways[0].startswith("vier und zwanzigste") and "dezember" in ways[0].lower() and any("komma" in w.lower() or "punkt" in w.lower() for w in ways)
    assert not any("janvier" in w for w in numbers.readings("illustration 1.1.".split(), "fr")[1][0])
    assert numbers.readings("cento miglia/h".split(), "it")[1][0] == ["miglia"] and len(numbers.readings(["km/h"], "ca")[0]) == 3
    assert len(numbers.readings(["CDU/CSU"], "de")[0]) == 2
    assert [w[0] for w in numbers.readings(["www.google.com"], "en")[0]][1:] == ["dot", "google", "dot", "com"]
    assert numbers.readings(["e.g."], "en").get(0, [[""]])[0][0] != "e"
    assert first("80 km/h", "en")[1].startswith("k")


def test_a_sign_is_no_punctuation():
    assert aligner._only_marks(["50", "%", "です", "。"], "ja") == [3] and aligner._only_marks(["50", "%", ","], "hr") == [2] and aligner._only_marks(["50", "%", ","], "en") == [2]


def test_a_footnote_behind_a_number_is_no_part_of_it():
    for text, bare in (("In 1990.[4]", "In 1990."), ("im 2005[4]", "im 2005"), ("about 50%[12] of", "about 50% of"), ("“no”[3] he", "“no” he")):
        a, b = (aligner._open(t.split(), "en") for t in (text, bare))
        said = lambda sounds, ways: [w[0] for w in ways.get(1, [[sounds[1]]]) if w[0]]  # a footnote may be left out
        assert said(*a) == said(*b), text


def test_a_table_of_numbers_without_spaces_does_not_break_the_reader():
    for sep in ",.:'":
        assert numbers.readings([sep.join(["12"] * 3000)], "en")[0]


def test_initials_behind_an_apostrophe():
    for word, code, spelled in (("l'URSS", "fr", True), ("dell'FBI", "it", True), ("L'URSS", "fr", True), ("l'arbre", "fr", False), ("L'Aquila", "it", False)):
        ways = numbers.readings(["Dans", word], code).get(1)
        assert bool(ways and len(ways) == 1 and any("/" in w or " " in w for w in ways[0]) and word.lower() in ways[0]) is spelled, word


def test_french_centuries_in_capitals():
    ways = numbers.readings("AU XVIIIE SIÈCLE ET AU XXE".split(), "fr")
    assert ways[1][0][0] == "diz huitième" and "vingtième" in ways[5][0]
    assert set(numbers.readings("LA VIE EST BELLE".split(), "fr").get(1, [["vie"]])[0][:5]) == {"vie"}
    assert numbers.readings(["10", "Мбит/с."], "ru")[1][-1][0].startswith("секунд")
