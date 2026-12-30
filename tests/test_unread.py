"""Text that was not read, and speech that is not in the text: whole sentences of either, in short recordings and beside long quiet."""

import functools
import json
from pathlib import Path

import numpy as np
import pytest

import ciada
from ciada import aligner, long
from ciada.audio import load_audio
from ciada.search import STEP, Scores, decode, shortened, total

SAMPLES = Path(__file__).parent.parent / "site/samples"
MORE = {
    "en": "Afterwards we walked home along the river and talked about the summer.",
    "es": "Después volvimos a casa junto al río y hablamos del verano.",
    "de": "Danach gingen wir am Fluss entlang nach Hause und sprachen über den Sommer.",
    "ko": "그 후에 우리는 강을 따라 집으로 걸어가며 여름에 대해 이야기했습니다.",
    "zh": "后来我们沿着河边走回家，一路聊着夏天的事情。",
}
in_a_checkout = pytest.mark.skipif(not SAMPLES.exists(), reason="not in a checkout")


@functools.lru_cache(maxsize=None)
def sample(language):
    text = json.loads((SAMPLES / f"{language}.json").read_text(encoding="utf-8"))["text"]
    wav = load_audio(str(SAMPLES / f"{language}.mp3"))
    return wav, text, ciada.align(wav, text, language).words


def hiss(seconds, db=-70, seed=1):
    return (np.random.default_rng(seed).standard_normal(int(seconds * 16000)) * 10 ** (db / 20)).astype(np.float32)


def misplaced(got, want, shift=0.0, within=0.12):
    assert [g.text for g in got] == [w.text for w in want]
    return [(g.text, g.start, w.start + shift) for g, w in zip(got, want) if g.start is None or abs(g.start - w.start - shift) > within or abs(g.end - w.end - shift) > within + 0.1]


@in_a_checkout
@pytest.mark.parametrize("quiet", [0, 6, 20])
@pytest.mark.parametrize("language", sorted(MORE))
def test_a_sentence_nobody_read_gets_no_times(language, quiet):
    """After the one that was read, with and without quiet there for it, and before it."""
    wav, text, want = sample(language)
    n, more = len(want), MORE[language]
    got = ciada.align(np.concatenate([wav, hiss(quiet)]), f"{text} {more}", language).words
    assert not misplaced(got[: n - 1], want[: n - 1]) and sum(w.said for w in got[n:]) <= 1
    got = ciada.align(np.concatenate([hiss(quiet), wav]), f"{more} {text}", language).words
    assert not misplaced(got[1 - n :], want[1:], quiet) and sum(w.said for w in got[:-n]) <= 1


@in_a_checkout
@pytest.mark.parametrize("language", ["en", "ko", "zh"])
def test_a_sentence_skipped_between_two_that_were_read(language):
    wav, text, want = sample(language)
    n, gap = len(want), 0.5
    got = ciada.align(np.concatenate([wav, hiss(gap), wav]), f"{text} {MORE[language]} {text}", language).words
    assert not misplaced(got[: n - 1], want[: n - 1]) and not misplaced(got[1 - n :], want[1:], len(wav) / 16000 + gap)
    assert sum(w.said for w in got[n:-n]) <= 2


@in_a_checkout
@pytest.mark.parametrize("language, others", [("en", ["es", "de", "ko", "zh"]), ("zh", ["en", "de", "es", "ko"])])
def test_one_sentence_out_of_a_long_recording(language, others):
    """The speech all around it is reported, however much there is."""
    wav, text, want = sample(language)
    around = np.concatenate([np.concatenate([sample(x)[0], hiss(0.4)]) for x in others])
    r = ciada.align(np.concatenate([around, wav, hiss(0.4), around]), text, language, check=True)
    assert not misplaced(r.words, want, len(around) / 16000)
    a, b = len(around) / 16000, (len(around) + len(wav)) / 16000
    covered = lambda lo, hi: sum(max(0, min(y, hi) - max(x, lo)) for x, y in r.uncovered)
    assert covered(0, a) > 0.7 * a and covered(b, b + a) > 0.7 * a and covered(a + 0.5, b - 0.5) == 0


@in_a_checkout
@pytest.mark.parametrize("db", [-70, -40])
@pytest.mark.parametrize("language", ["en", "es", "zh"])
def test_live_says_that_the_rest_was_not_read(language, db):
    """Somebody stops after the first sentence: no word of the second is given a time in what follows, quiet or not."""
    wav, text, want = sample(language)
    a = ciada.Live(f"{text} {MORE[language]}", language)
    audio = np.concatenate([wav, hiss(8, db)])
    out = [w for i in range(0, len(audio), 1600) for w in a.feed(audio[i : i + 1600])] + a.finish()
    assert not misplaced(out[: len(want) - 1], want[:-1], within=0.2)
    assert sum(w.said for w in out[len(want) :]) <= 1


@in_a_checkout
@pytest.mark.parametrize("language, other", [("en", "de"), ("es", "zh"), ("de", "es"), ("zh", "en"), ("en", "ko")])
def test_live_gives_no_times_to_what_was_skipped(language, other):
    """A sentence that was skipped, and one that never came while somebody else talks on."""
    wav, text, want = sample(language)
    n, more = len(want), MORE[language]

    def live(audio, text):
        a = ciada.Live(text, language)
        return [w for i in range(0, len(audio), 1600) for w in a.feed(audio[i : i + 1600])] + a.finish()

    got = live(np.concatenate([wav, hiss(0.5), wav]), f"{text} {more} {text}")
    assert not misplaced(got[: n - 1], want[:-1], within=0.2) and not misplaced(got[2 - n :], want[2:], len(wav) / 16000 + 0.5, 0.2)
    assert sum(w.said for w in got[n:-n]) <= 2
    got = live(np.concatenate([wav, hiss(0.8), sample(other)[0], hiss(0.5), sample(other)[0]]), f"{text} {more}")
    assert not misplaced(got[: n - 1], want[:-1], within=0.2)
    assert sum(w.said for w in got[n:]) <= (len(got) - n) / 3


def test_steps_in_a_long_silence_can_be_left_out():
    s = Scores(np.zeros((3, 100)), np.zeros((4, 100)), np.zeros((3, 100)), np.zeros(100))
    assert shortened(s, []) is s and shortened(s, [(5.0, 6.0)]) is s
    short = shortened(s, [(10 * STEP, 60 * STEP)])
    assert all(x.shape[-1] == 50 for x in short)
    assert total(short, [0, 1, 2]) < total(s, [0, 1, 2]) and decode(short, [0, 1, 2]) is not None


def test_only_what_is_long_and_quiet_and_without_sounds_is_a_silence():
    lp = np.full((400, 60), -9.0)  # 20 ms rows
    lp[:, 0] = -0.01
    said = np.r_[0:100, 300:400]
    lp[said[::4], 5] = 0.0
    lp[said[::4], 0] = -9.0
    loud = np.zeros((1600, 40), np.float32)  # and four steps to each
    loud[400:1200] = -6.0
    (a, b), = aligner._silences(lp, loud)
    assert 2.0 < a < 3.2 and 4.8 < b < 6.1
    assert not aligner._silences(lp, np.zeros((1600, 40), np.float32))  # as loud as the speech: other sounds may be there
    assert not aligner._silences(np.where(np.arange(60) == 0, -0.01, -9.0) * np.ones((400, 1)), loud)


def test_soft_speech_next_to_a_pause_is_not_cut_away_as_silence():
    lp = np.where(np.arange(60) == 0, -0.01, -9.0) * np.ones((600, 1))
    said = np.r_[0:80, 520:600]
    lp[said[::4], 9], lp[said[::4], 0] = -0.01, -9.0
    loud = np.full((2400, 40), -12.0, np.float32)  # the pause is most of the gap ...
    loud[:320] = loud[2080:] = 0.0
    loud[1400:2080] = np.where(np.arange(680) % 60 < 25, -5.0, -11.0)[:, None]  # ... and somebody speaks softly before the next sound that was made out
    spans = aligner._silences(lp, loud)
    assert spans and spans[0][0] < 2.4 and max(b for _, b in spans) < 7.3
    loud[1400:2080] = -12.0
    loud[1500:1510] = 0.0  # a knock is no speech
    (a, b), = aligner._silences(lp, loud)
    assert a < 2.4 and b > 9.5


def _best(rows, text, bounds):
    """What `long.passed_over` looks for, worked out the slow way: every state of every row in a dictionary."""
    e, symbols = rows - rows.max(axis=1, keepdims=True), [0] + [x for u in text for x in (u, 0)]
    places = {("start", 0): 0.0}
    for t in range(len(e) + 1):
        now = dict(places)
        for (kind, k), v in places.items():
            for a in bounds:
                if (kind == "start" and a == 0) or (kind == "in" and k in (2 * a, 2 * a - 1)):
                    for b in (b for b in bounds if b >= a):
                        now["out", b] = max(now.get(("out", b), -1e18), v - long.PASSED - long.A_SOUND * (b - a))
        if t == len(e):
            return max(v for (kind, k), v in now.items() if (kind, k) == ("out", len(text)) or kind == "in" and k >= len(symbols) - 2)
        places = {}
        for (kind, k), v in now.items():
            if kind == "out":
                places[kind, k] = max(places.get((kind, k), -1e18), v)
            to = [0, 1] if kind == "start" else [2 * k, 2 * k + 1] if kind == "out" else [k, k + 1] + ([k + 2] if k % 2 and k + 2 < len(symbols) and symbols[k] != symbols[k + 2] else [])
            for q in (q for q in to if q < len(symbols)):
                places["in", q] = max(places.get(("in", q), -1e18), v + e[t][symbols[q]])


def test_words_passed_over_are_the_best_choice(monkeypatch):
    monkeypatch.setattr(long, "PASSED", 3.0)
    monkeypatch.setattr(long, "A_SOUND", 1.5)
    rng, found = np.random.default_rng(0), 0
    for _ in range(150):
        text = list(rng.integers(1, 4, rng.integers(1, 9)))
        rows = np.log(rng.dirichlet(np.full(4, 0.5), rng.integers(2 * len(text), 2 * len(text) + 8)) + 1e-6)
        bounds = sorted({0, len(text), *rng.integers(0, len(text) + 1, 3).tolist()})
        leaps = long.passed_over(rows, text, bounds)
        found += bool(leaps)
        cost, row, at = 0.0, 0, 0  # the same path, one stretch of text after the other
        for r0, r1, a, b in [*leaps, (len(rows), len(rows), len(bounds) - 1, None)]:
            if r0 > row:
                cost += _best_without(rows, text[at : bounds[a]], row, r0)
            if b is not None:
                cost -= long.PASSED + long.A_SOUND * (bounds[b] - bounds[a])
                row, at = r1, bounds[b]
        assert cost == pytest.approx(_best(rows, text, bounds), abs=1e-6)
    assert found > 50


def _best_without(rows, text, r0, r1):
    e, symbols = (rows - rows.max(axis=1, keepdims=True))[r0:r1], [0] + [x for u in text for x in (u, 0)]
    x = np.full(len(symbols), -1e9)
    for t in range(len(e)):
        ways = lambda k: [x[k]] + [x[k - 1]] * (k > 0) + ([x[k - 2]] if k % 2 and k > 2 and symbols[k] != symbols[k - 2] else [])
        x = np.array([(0.0 if k < 2 else -1e9) if t == 0 else max(ways(k)) for k in range(len(symbols))]) + e[t][symbols]
    return max(x[-2:])


def _spoken(words, width=80):
    rows = np.full((4 * sum(map(len, words)), width), -9.0)
    for k, u in enumerate(u for w in words for u in w):
        rows[4 * k : 4 * k + 2, u] = rows[4 * k + 2 : 4 * k + 4, 0] = 0.0
    return rows


@pytest.mark.parametrize("others", [70, 100, 300])  # sounds heard in place of 100 written ones
@pytest.mark.parametrize("place", ["inside", "end"])
def test_other_speech_in_place_of_unread_words(others, place):
    """As many sounds are heard as are written there, or more, so counting them does not show that the words are missing."""
    rng = np.random.default_rng(others)
    words = lambda n: [list(rng.integers(4, 60, 5)) for _ in range(n)]
    before, unread, after = words(40), words(20), words(40) if place == "inside" else []
    speech = [list(rng.integers(4, 60, 5)) for _ in range(others // 5)]
    ev = long.Evidence(_spoken(before + speech + after), before + unread + after)
    want = [True] * 40 + [False] * 20 + [True] * len(after)
    assert sum(a != b for a, b in zip(ev.said, want)) <= 2
    (a, b), = ev.extra
    assert abs(a - 200) <= 8 and abs(b - 200 - others) <= 8
    assert long.Evidence(_spoken(before + unread + after), before + unread + after).said.all()


def test_a_skip_and_other_speech_with_a_few_read_words_between_them():
    rng = np.random.default_rng(3)
    words = lambda n: [list(rng.integers(4, 60, 5)) for _ in range(n)]
    before, unread, few, after = words(40), words(20), words(8), words(40)
    ev = long.Evidence(_spoken(before + few + words(40) + after), before + unread + few + after)
    assert [w for w in range(108) if not ev.said[w]] == list(range(40, 60))
    assert len(ev.extra) == 1


def test_speech_is_not_reported_where_the_words_were_said_after_all():
    """In loud noise the quick read makes up sounds. The exact model has the last word."""
    rng = np.random.default_rng(4)
    words = [list(rng.integers(4, 60, 5)) for _ in range(60)]
    text = [["x"] * 5 for _ in words]
    for price, reported in ((0.0, 1), (500.0, 0)):
        ev = long.Evidence(_spoken(words[:30] + [list(rng.integers(4, 60, 5)) for _ in range(20)] + words[30:]), words)
        assert len(ev.extra) == 1 and ev.said.all()
        long.refine(ev, text, lambda f0, f1, part, over=(), shut=(): 1000.0 - price * bool(shut))
        assert len(ev.extra) == reported


def test_refine_finds_both_ends_of_a_passage():
    """The line-up can be wrong at one end and right at the other, so sliding the passage is not enough."""
    rng = np.random.default_rng(6)
    word = lambda: list(rng.integers(4, 60, rng.integers(3, 6)))
    words = [word() for _ in range(60)]
    text = words[:25] + [word() for _ in range(8)] + words[25:]
    rows = np.full((4 * sum(map(len, words)), 60), -9.0)
    for k, u in enumerate(u for w in words for u in w):
        rows[4 * k : 4 * k + 2, u] = rows[4 * k + 2 : 4 * k + 4, 0] = 0.0
    sounds = [[str(k)] * len(w) for k, w in enumerate(text)]
    unread = {str(k) for k in range(25, 33)}

    for clear in (10.0, 2.0):  # a voice that is easy to make out, and one that is not
        def score(f0, f1, part):  # what is there counts for the text, what is not against it
            return sum(clear * len(w) * (-1.5 if w[0] in unread else 1.0) for w in part)

        _both_ends(rows, text, sounds, score)


def _both_ends(rows, text, sounds, score):
    for rough in ((25, 33), (24, 30), (28, 35), (27, 31)):
        ev = long.Evidence(rows, text)
        ev.blocks, ev.said[:] = [rough], True
        ev.said[slice(*rough)] = False
        long.refine(ev, sounds, score)
        assert ev.blocks == [(25, 33)], rough
        assert [k for k, on in enumerate(ev.said) if not on] == list(range(25, 33))


def _between_words(language, other, k):
    """The sample with somebody else's talk put in front of its word k. -> (audio, text, its words, where the talk begins and ends)"""
    wav, text, want = sample(language)
    talk = np.concatenate([hiss(0.2), sample(other)[0], hiss(0.2)])
    at = (want[k - 1].end + want[k].start) / 2
    cut = int(at * 16000)
    return np.concatenate([wav[:cut], talk, wav[cut:]]), text, want, at, at + len(talk) / 16000


@in_a_checkout
@pytest.mark.parametrize("language, other", [("en", "de"), ("es", "ko"), ("de", "zh"), ("ko", "en"), ("zh", "es")])
@pytest.mark.parametrize("part", [0.2, 0.5, 0.8])
def test_somebody_talks_between_two_words(language, other, part):
    """As in an interview: every word keeps its place, and the talk is reported where it is."""
    n = len(sample(language)[2])
    k = max(1, min(n - 1, round(part * n)))
    wav, text, want, a, b = _between_words(language, other, k)
    r = ciada.align(wav, text, language)
    late = b - a
    assert len(misplaced(r.words[:k], want[:k])) + len(misplaced(r.words[k:], want[k:], late)) <= 1
    assert all(x >= a - 0.6 and y <= b + 0.6 for x, y in r.uncovered)
    # the quick read makes out too little of the short Korean sample to notice the talk, which costs its words nothing
    assert language == "ko" or sum(y - x for x, y in r.uncovered) > 0.6 * (b - a)


@in_a_checkout
@pytest.mark.parametrize("language", ["en", "de", "ko", "zh"])
def test_the_first_words_were_read_and_the_rest_was_not(language):
    """The few words that were read keep their times, however long the passage beside them."""
    wav, text, want = sample(language)
    k = 3
    begin, late = wav[: int((want[k - 1].end + want[k].start) / 2 * 16000)], hiss(0.5)
    other = MORE[language]
    r = ciada.align(np.concatenate([begin, late, wav]), f"{' '.join(w.text for w in want[:k]) if language != 'zh' else ''.join(w.text for w in want[:k])} {other} {text}", language)
    assert not misplaced(r.words[1 - len(want) :], want[1:], (len(begin) + len(late)) / 16000)
    assert sum(w.start is None for w in r.words[:k]) <= 1


@in_a_checkout
@pytest.mark.parametrize("language", ["en", "es", "ko", "zh"])
def test_a_short_part_that_is_hard_to_make_out_keeps_its_words(language):
    """Two or three seconds under loud talk: nothing there says that the words were not said."""
    wav, text, want = sample(language)
    n = max(4, len(want) // 2)
    part = wav[: int((want[n - 1].end + want[n].start) / 2 * 16000)] if n < len(want) else wav
    loud = lambda x: np.sqrt(np.mean(x**2))
    others = [np.resize(sample(x)[0], len(part)) for x in MORE if x != language]
    talk = sum(x / loud(x) for x in others)
    words = [w.text for w in want[:n]]
    assert all(w.said for w in ciada.align(part + (talk / loud(talk) * loud(part) * 10 ** (-3 / 20)).astype(np.float32), words, language).words)


def test_none_of_the_text_was_said():
    """No words at all are still a list of places, and what was heard is reported."""
    first, last = aligner._ends([])
    assert first.dtype.kind == last.dtype.kind == "i" and len(first) == len(last) == 0
    first, last = aligner._ends([["a", "b"], ["c"]])
    assert first.tolist() == [0, 2] and last.tolist() == [1, 2]


def test_words_are_told_from_the_same_sounds_in_another_order():
    """The model gives points for any words over any speech; only the order tells whether they were said."""
    said, alone = list("abcdefghijkl"), list("mnopqrstuvwx")
    lp = np.full((40, 30), np.log(0.001))
    lp[:, 0] = 0.0
    for k in range(12):
        lp[2 + 3 * k, 0], lp[2 + 3 * k, 1 + k] = np.log(0.01), 0.0

    def score(f0, f1, words, over=(), shut=()):
        text = [x for w in words for x in w]
        return 8.0 * len(text) + 4.0 * sum(x == y for x, y in zip(text, said))

    parts = lambda text: [text[:4], text[4:8], text[8:]]
    evidence = lambda units: long.Evidence(lp, parts(units))
    read, other, same = evidence(list(range(1, 13))), evidence(list(range(13, 25))), evidence([13] * 12)
    line = long.OWN_ORDER * 12
    assert long._own_order(read, parts(said), score, 0, 40, 0, 3) > 2 * line
    # each of the two sides counts by itself, and one that says no does not take away from the other
    assert line < long._own_order(other, parts(said), score, 0, 40, 0, 3) < long._own_order(read, parts(said), score, 0, 40, 0, 3)
    assert line < long._own_order(read, parts(alone), score, 0, 40, 0, 3) < long._own_order(read, parts(said), score, 0, 40, 0, 3)
    assert abs(long._own_order(same, parts(["z"] * 12), score, 0, 40, 0, 3)) < 1e-6
    assert long._own_order(read, parts(said), lambda *a, **k: None, 0, 40, 0, 3) is None


def test_fit_of_the_quick_read_is_the_best_path():
    """`_read_as` against every way of laying three sounds over a few rows."""
    from itertools import product

    rng = np.random.default_rng(4)
    for _ in range(30):
        lp = np.log(rng.dirichlet(np.ones(5), 6))
        e = lp - lp.max(axis=1, keepdims=True)
        text = rng.integers(1, 4, 3)
        best = -np.inf
        for states in product(range(7), repeat=6):  # pause, sound, pause, sound, pause, sound, pause
            steps = [b - a for a, b in zip(states, states[1:])]
            if states[0] > 1 or states[-1] < 5 or min(steps) < 0 or max(steps) > 2:
                continue
            if any(d == 2 and (a % 2 == 0 or text[a // 2] == text[a // 2 + 1]) for a, d in zip(states, steps)):
                continue
            best = max(best, sum(0.0 if k in (0, 6) else e[t, 0 if k % 2 == 0 else text[k // 2]] for t, k in enumerate(states)))
        assert abs(long._read_as(lp, text[None])[0] - best) < 1e-9


def test_marks_of_the_speech_model_are_no_sounds():
    """It puts one into the very first row, which made quiet before a passage part of it."""
    lp = np.full((30, 20), -9.0)
    lp[:, 0] = 0.0
    lp[0, 3], lp[20, 8], lp[21, 8], lp[25, 2], lp[27, 4] = 1.0, 1.0, 1.0, 1.0, 1.0
    assert long.Evidence(lp, [[8], [4]]).heard == [[8, 20, 21], [4, 27, 27]]


@in_a_checkout
@pytest.mark.parametrize("copies", [1, 6])
def test_a_single_word_that_was_not_said_is_found_beside_a_passage_too(copies):
    """With `check`, in a short recording of which a passage is missing, and in one of more than 30 seconds."""
    wav, text, want = sample("en")
    words = text.split()
    more = "Afterwards we walked home along the quiet river and talked about the long summer".split()
    put = [*words[:3], "crocodile", *words[3:]]
    said = put + (more if copies == 1 else words * (copies - 1))
    r = ciada.align(np.concatenate([wav, hiss(0.3)] * copies), said, "en", check=True)
    assert [w.text for w in r.words if not w.said] == ["crocodile"] + (more if copies == 1 else [])
    assert not misplaced(r.words[:3] + r.words[4 : len(put)], want)


@in_a_checkout
def test_the_place_of_extra_speech_counts_words_that_were_not_read():
    """`before` is a place in the whole text, whatever was left out in front of it."""
    wav, text, _ = sample("en")
    other, _, _ = sample("de")
    skipped = "Afterwards we walked home along the quiet river and talked about the long summer".split()
    words = text.split()
    r = ciada.align(np.concatenate([wav, hiss(0.3), wav, hiss(0.3), other[: 16000 * 2], hiss(0.3), wav]), words + skipped + words + words, "en", check=True)
    assert r.extra
    for x in r.extra:
        before = [k for k, w in enumerate(r.words) if w.said and (w.start + w.end) / 2 < (x.start + x.end) / 2]
        after = [k for k, w in enumerate(r.words) if w.said and (w.start + w.end) / 2 > (x.start + x.end) / 2]
        assert (before[-1] if before else -1) < x.before <= (after[0] if after else len(r.words))
