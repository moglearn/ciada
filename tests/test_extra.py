"""Speech that is not in the text."""

import json
from pathlib import Path

import numpy as np
import pytest

import ciada
from ciada import Alignment, Word
from ciada import extra as extras
from ciada import network, search
from ciada.__main__ import shown
from ciada.aligner import Extra, Sound, _count_all, _scorer
from ciada.audio import load_audio
from ciada.network import Scores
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

    class Heard:
        steps = int(1.2 / extras.STEP)

    def score(sounds, word, part=None):
        """Every row holds its own sound."""
        steps = len(range(*(part or slice(None)).indices(Heard.steps)))
        rows = np.repeat(np.array([[ord(x or " ")] for x in [*sounds, None]], float), steps, axis=1)
        return Scores(rows[:-1], rows, rows[:-1], np.zeros(steps))

    text = lambda s: "".join(chr(int(x)) for x in s.change[:, 0])

    def decode(s, word):
        t = np.arange(len(text(s))) * 0.08
        return search.Path(t, t + 0.08, t, t, t, 0.0)

    monkeypatch.setattr(extras.search, "total", lambda s, word: 100.0 if text(s) == "katmilson" and word == [0, 0, 0, 1, 1, 1, 2, 2, 2] else 0.0)
    monkeypatch.setattr(extras.search, "decode", decode)
    at = lambda i: extras.FRAME * read[i][1] + extras.FIRST_FRAME
    start, end = np.array([at(0), at(6)]), np.array([at(2) + 0.03, at(8) + 0.03])
    assert extras.find(score, Heard(), np.zeros((40, 127)), words, start, end, [False, False]) == [extras.Insertion(1, ["m", "i", "l"])]
    assert extras.find(score, Heard(), np.zeros((40, 127)), words, start, end, [True, True]) == []


def test_scores_around_new_sounds_are_those_of_the_new_text(monkeypatch):
    """Only the scores next to the new sounds are worked out, and they are what the whole new text would give."""
    words = [["k", "a", "t"], ["i"], ["s", "o", "n"], ["a", "m"], ["e"]]
    net = network.default()
    rng = np.random.default_rng(0)
    heard = net.listen(rng.normal(size=(400, 40)).astype(np.float32), rng.normal(size=(100, 704)).astype(np.float32), np.full((100, 127), -4.8, np.float32))
    score = _scorer(net, heard)
    seen = []
    monkeypatch.setattr(extras.search, "total", lambda s, word: seen.append((s, word)) or 1000.0 * len(seen))
    monkeypatch.setattr(extras.search, "decode", lambda s, word: None)
    start, end = np.arange(5) * 0.4, np.arange(5) * 0.4 + 0.3
    for place in range(6):
        for new in (["ʌ"], ["ʌ", "m"], ["b", "e", "t", "a"]):
            seen.clear()
            extras._worth(score, heard, words, start, end, [extras._Trial(place, ["o"], 1.0, 1.1, 30.0), extras._Trial(place, new, 1.0, 1.1, 30.0)])
            got, word = seen[-1]
            a, b = max(0, place - extras.WORDS), min(5, place + extras.WORDS)
            sounds, all_words = search.flat([*words[:place], new, *words[place:]])
            first = len(search.flat(words[:a])[0])
            full = net.pairs(heard, sounds, all_words)
            s0 = int(((end[a - 1] + start[a]) / 2 if a else 0.0) / extras.STEP)
            for name in ("change", "to_pause", "from_pause"):
                x = getattr(got, name)
                np.testing.assert_allclose(x, getattr(full, name)[first : first + len(x), s0 : s0 + x.shape[1]], atol=1e-4)
            assert word == search.flat([*words[a:place], new, *words[place:b]])[1]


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


@pytest.mark.parametrize("language", ["en", "ko", "zh"])
def test_a_short_recording_of_a_text_that_was_not_read_in_full(language):
    """Under 30 seconds too: the words beside a missing sentence stay where they are, and a text read twice is timed in one reading."""
    path = Path(__file__).parent.parent / "site/samples"
    if not path.exists():
        pytest.skip("not in a checkout")
    text = json.loads((path / f"{language}.json").read_text(encoding="utf-8"))["text"]
    wav = load_audio(str(path / f"{language}.mp3"))
    want = ciada.align(wav, text, language).words
    a, b = len(want) // 3, 2 * len(want) // 3
    cut = lambda t: int(t * 16000)
    pause = np.random.default_rng(1).standard_normal(6400).astype(np.float32) * 10 ** (-70 / 20)
    part = np.concatenate([wav[: cut(want[a - 1].end)], pause, wav[cut(want[b].start) :]])
    shift = want[a - 1].end + 0.4 - want[b].start
    got = ciada.align(part, text, language).words
    far = [w.text for g, w, s in [(g, w, 0.0) for g, w in zip(got[: a - 1], want)] + [(g, w, shift) for g, w in zip(got[b + 1 :], want[b + 1 :])] if g.start is None or abs(g.start - w.start - s) > 0.1]
    assert len(far) <= 1, far
    twice = np.concatenate([wav, pause, wav])
    starts = [w.start for w in ciada.align(twice, text, language).words if w.start is not None]
    assert len(starts) >= len(want) - 1 and max(starts) - min(starts) < len(wav) / 16000
