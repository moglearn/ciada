"""Live alignment of real speech, the samples of the site, against `align` on the same clip."""

import json
from pathlib import Path

import numpy as np
import pytest

import ciada
from ciada.audio import load_audio
from ciada.follow import follow
from ciada.sounds import unit_table, units

SAMPLES = Path(__file__).parent.parent / "site/samples"
pytestmark = pytest.mark.skipif(not SAMPLES.exists(), reason="not in a checkout")


def sample(language):
    text = json.loads((SAMPLES / f"{language}.json").read_text(encoding="utf-8"))["text"]
    wav = load_audio(str(SAMPLES / f"{language}.mp3"))
    return wav, text, ciada.align(wav, text, language).words


def live(wav, text, language, chunk=1600):
    a = ciada.Live(text, language)
    out = [w for i in range(0, len(wav), chunk) for w in a.feed(wav[i : i + chunk])]
    out += a.finish()
    assert out == a.words and a.position == len(out)
    return out


def close(got, want, shift=0.0, within=0.15):
    assert [w.text for w in got] == [w.text for w in want]
    # an end can come out early where the next sound had not been heard yet, more so on some processors than on others
    far = [(g.text, g.start, g.end, w.start + shift, w.end + shift) for g, w in zip(got, want) if not g.said or abs(g.start - w.start - shift) > within or abs(g.end - w.end - shift) > within + 0.2]
    assert not far


def hiss(seconds, db=-45, seed=1):
    return (np.random.default_rng(seed).standard_normal(int(seconds * 16000)) * 10 ** (db / 20)).astype(np.float32)


@pytest.mark.parametrize("language", ["en", "es", "de", "ko", "zh"])
def test_live_agrees_with_align(language):
    wav, text, want = sample(language)
    close(live(wav, text, language), want)


@pytest.mark.parametrize("language", ["en", "es"])
def test_speech_before_the_text_is_passed_over(language):
    wav, text, want = sample(language)
    other = sample("en" if language == "es" else "de")[0][: 3 * 16000]
    close(live(np.concatenate([other, hiss(0.4, -70), wav]), text, language), want, 3.4)


def test_a_false_start_is_passed_over():
    wav, text, want = sample("en")
    n = int(want[3].end * 16000)
    got = live(np.concatenate([wav[:n], hiss(0.3, -70), wav]), text, "en")
    close(got[4:], want[4:], n / 16000 + 0.3)


def test_speech_after_the_text_does_not_take_its_last_word():
    wav, text, want = sample("en")
    half = len(want) // 2
    close(live(wav, [w.text for w in want[:half]], "en"), want[:half])


def test_no_word_is_put_in_the_noise_before_the_speech():
    wav, text, want = sample("en")
    close(live(np.concatenate([hiss(10), wav]), text, "en"), want, 10.0)


def test_long_pauses_do_no_harm():
    wav, text, want = sample("es")
    cut = int((want[3].end + want[4].start) / 2 * 16000)
    got = live(np.concatenate([wav[:cut], hiss(15, -60), wav[cut:]]), text, "es")
    close(got[:3] + got[5:], want[:3] + want[5:], 0.0, 15.2)
    close(got[5:], want[5:], 15.0)


@pytest.mark.parametrize("language", ["en", "es", "de", "ko", "zh"])
def test_the_last_word_is_kept_when_the_audio_stops_with_it(language):
    wav, _, want = sample(language)
    for n in (len(want) // 2, len(want) - 1, len(want)):
        words = [w.text for w in want[:n]]
        got = live(wav[: int(want[n - 1].end * 16000)], words, language)
        assert [w.text for w in got if not w.said] == [], n
        assert got[-1].end <= want[n - 1].end + 1e-3  # not in the silence that is only heard, not there


@pytest.mark.parametrize("language", ["en", "es", "de"])
def test_a_word_cut_off_at_its_beginning_was_not_said(language):
    wav, text, want = sample(language)
    k = max(range(len(want) // 2, len(want)), key=lambda i: want[i].end - want[i].start)  # a long word
    got = live(wav[: int((want[k].start + 0.06) * 16000)], text, language)
    assert [w.said for w in got] == [i < k for i in range(len(want))]


@pytest.mark.parametrize("seconds", [0.0, 0.01, 0.1, 0.3])
def test_hardly_any_audio_is_no_error(seconds):
    assert [w.said for w in live(np.zeros(int(seconds * 16000), np.float32), "there are", "en")] == [False, False]


def test_noise_alone_holds_no_words():
    assert not any(w.said for w in live(np.full(48000, 0.01, np.float32), "there are different ways", "en"))


def test_marks_that_are_items_of_their_own_stay_in_their_place():
    wav, text, want = sample("en")
    words = [w.text for w in want]
    got = live(wav, ["“", words[0], ",", "-", *words[1:], "."], "en")
    assert [w.text for w in got] == ["“", words[0], ",", "-", *words[1:], "."]
    close([w for w in got if w.said], want)


def test_follow_tells_other_speech_from_the_text():
    ids = lambda words: [[u for s in w for u in units(s)] for w in words]
    text = ids(["mundo", "kanta", "seri", "folka"])
    flat = lambda words: [u for w in words for u in w]
    other = flat(ids(["ʃiʃuʃiʃuʃiʃu"]))
    table = unit_table()
    got = follow(flat(text[:3]), text, table)
    assert not got.asides and got.reached == 3 and got.worth[:3] == [5, 5, 4] and got.worth[3] == 0
    got = follow(other + flat(text[:2]), text, table)
    assert got.asides == [(0, len(other), 0)] and got.worth[:2] == [5, 5]
    got = follow(flat(text[:2]) + other + flat(text[2:]), text, table)
    assert got.asides == [(10, 10 + len(other), 2)] and got.reached == 4
    got = follow(flat(text) + other, text, table)
    assert got.asides == [(19, 19 + len(other), 4)]
    assert follow(other, text, table).worth == [0, 0, 0, 0]
    assert follow([], text, table) == ([], [0, 0, 0, 0], [], [], [], 0)
    assert follow([1, 2], [], table) == ([-1, -1], [], [], [], [], 0)


def test_follow_goes_on_after_words_that_were_not_read():
    ids = lambda words: [[u for s in w for u in units(s)] for w in words]
    said, skipped, more = ids(["mundo", "kanta"]), ids(["ʃiʃuʃi", "ʒeʒoʒe"]), ids(["seri", "folka", "petani"])
    flat = lambda words: [u for w in words for u in w]
    text, table = said + skipped + more, unit_table()
    got = follow(flat(said + more), text, table)
    assert got.left_out == [(2, 4)] and not got.asides and got.reached == 7
    assert got.word == [i for i, w in enumerate(text) if i not in (2, 3) for _ in w]
    # something else of about that length in their place: those words, read another way, and no other speech
    for other in ("bubabubabu", "mamɔmamɔmamɔma"):
        got = follow(flat(said) + flat(ids([other])) + flat(more), text, table)
        assert not got.asides and got.reached == 7 and got.word[-len(flat(more)) :] == [i for i in (4, 5, 6) for _ in text[i]]
    # one sound more or less is no reason to leave a word out
    got = follow(flat(said)[1:] + flat(skipped + more), text, table)
    assert not got.left_out and not got.asides


@pytest.mark.parametrize("language", ["en", "es"])
def test_live_goes_on_after_a_sentence_that_was_not_read(language):
    wav, text, want = sample(language)
    a, b = len(want) // 3, 2 * len(want) // 3
    cut = lambda w: int(w * 16000)
    # the words between a and b are cut out of the audio
    short = np.concatenate([wav[: cut(want[a - 1].end)], hiss(0.4, -70), wav[cut(want[b].start) :]])
    shift = want[a - 1].end + 0.4 - want[b].start
    got = live(short, text, language)
    assert len(got) == len(want)
    close(got[b + 2 :], want[b + 2 :], shift)


@pytest.mark.parametrize("language", ["en", "es"])
def test_a_short_prompt_becomes_final_in_the_silence_after_it(language):
    wav, _, want = sample(language)
    k = max(range(len(want) - 1), key=lambda i: want[i + 1].start - want[i].end)  # words before the longest pause
    words = [w.text for w in want[max(k - 1, 0) : k + 1]]
    cut = wav[max(0, int((want[max(k - 1, 0)].start - 0.05) * 16000)) : int((want[k].end + 0.05) * 16000)]
    a = ciada.Live(words, language)
    audio = np.concatenate([hiss(0.3, -70), cut, hiss(4.5, -70)])
    got = [w for i in range(0, len(audio), 1600) for w in a.feed(audio[i : i + 1600])]
    assert [w.text for w in got] == words  # without finish()
