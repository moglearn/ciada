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
