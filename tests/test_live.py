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
    assert follow([], text, table) == ([], [0, 0, 0, 0], [], 0)
