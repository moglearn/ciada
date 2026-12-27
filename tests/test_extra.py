"""Speech that is not in the text."""

import json

import numpy as np

from ciada import Alignment, Word
from ciada import extra as extras
from ciada import search
from ciada.__main__ import shown
from ciada.aligner import Extra, Sound, _count_all
from ciada.sounds import units


def _read(sounds, first=10, each=4):
    """The quick read of a recording: (unit, first row, last row) for each sound."""
    return [(units(s)[0], first + each * i, first + each * i + 1) for i, s in enumerate(sounds)]


def test_partners_leave_the_odd_ones_out():
    u = lambda text: [units(s)[0] for s in text]
    partner, cost = extras._partners(u("kabst"), u("kast"))
    assert partner.tolist() == [0, 1, -1, 2, 3] and cost == 1
    partner, cost = extras._partners(u("ka"), [])
    assert partner.tolist() == [-1, -1] and cost == 2


def test_candidates_are_the_sounds_with_no_partner():
    words = [["k", "a", "t"], ["s", "o", "n"]]
    read = _read(["k", "a", "t", "m", "i", "l", "s", "o", "n"])
    at = lambda i: extras.FRAME * read[i][1] + extras.FIRST_FRAME
    found = extras._candidates(read, words, np.array([at(0), at(6)]), np.array([at(2) + 0.03, at(8) + 0.03]))
    assert (1, 3, 6) in found
    assert all(0 <= k <= 2 and i < j for k, i, j in found)
    assert extras._candidates([], words, np.zeros(2), np.zeros(2)) == set()


def test_find_takes_what_makes_the_text_fit_better(monkeypatch):
    """A recording of "kat mil son" with the text "kat son": only a text with those three sounds in the middle fits."""
    words = [["k", "a", "t"], ["s", "o", "n"]]
    read = _read(["k", "a", "t", "m", "i", "l", "s", "o", "n"])
    monkeypatch.setattr(extras, "quick_read", lambda lp: read)

    class Net:
        def pairs(self, part, sounds, word):
            return sounds

    class Heard:
        steps = int(1.2 / extras.STEP)

        def part(self, a, b):
            return self

    def decode(sounds, word):
        t = np.arange(len(sounds)) * 0.08
        return search.Path(t, t + 0.08, t, t, t, 0.0)

    monkeypatch.setattr(extras.search, "total", lambda sounds, word: 100.0 if "katmilson" == "".join(sounds) else 0.0)
    monkeypatch.setattr(extras.search, "decode", decode)
    at = lambda i: extras.FRAME * read[i][1] + extras.FIRST_FRAME
    start, end = np.array([at(0), at(6)]), np.array([at(2) + 0.03, at(8) + 0.03])
    assert extras.find(Net(), Heard(), np.zeros((40, 127)), words, start, end, [False, False]) == [extras.Insertion(1, ["m", "i", "l"])]
    assert extras.find(Net(), Heard(), np.zeros((40, 127)), words, start, end, [True, True]) == []


def test_places_count_the_words_that_were_not_said_too():
    more = [Extra(0.0, 0.1, 0), Extra(0.5, 0.6, 1), Extra(0.9, 1.0, 2)]
    _count_all(more, np.array([False, True, False, True]))
    assert [x.before for x in more] == [1, 3, 4]


def test_it_is_written_out():
    word = lambda t, a, b: Word(t, a, b, [Sound("a", a, b)])
    r = Alignment([word("one", 0.1, 0.4), word("two", 1.0, 1.4)], [], 2.0, 6.0, None, [Extra(0.5, 0.8, 1, ["ʌ", "m"]), Extra(1.5, 1.8, 2, ["o"])])
    lines = shown(r).splitlines()
    assert [x.split()[0] for x in lines] == ["word", "one", "...", "two", "..."] and "not in the text: ʌ m" in lines[2]
    assert json.loads(json.dumps(r.to_dict()))["extra"][0] == {"start": 0.5, "end": 0.8, "before": 1, "sounds": ["ʌ", "m"]}
    assert 'name = "extra"' in r.to_textgrid() and "size = 3" in r.to_textgrid()
    r.extra = []
    assert "extra" not in r.to_textgrid() and "..." not in shown(r)
