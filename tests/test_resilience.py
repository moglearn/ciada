"""Real files, real text and odd calls: each test is a fault that was found by using the package as a stranger would."""

import numpy as np
import pytest

import ciada
from ciada import aligner, long, search
from ciada.aligner import Alignment, Sound, Word, spell, split
from ciada.audio import AudioError, Stream, load_audio, raise_by
from ciada.codes import CODES, known
from ciada.network import Scores
from ciada.text import choose


def _voice(seconds: float, rate: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    v = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 30)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    return (0.1 * v).astype(np.float32)


# ---------------------------------------------------------------- audio
def test_integers_in_wide_types_keep_their_loudness():
    x = (_voice(0.5) * 32767).astype(np.int16)
    for y in (x.tolist(), x.astype(np.int64), x.astype(np.int32), x.astype(np.int32) * 256, x.astype(np.int32) * 65536):
        assert np.abs(load_audio(y) - x / 32768).max() < 1e-4


def test_stereo_whose_sides_cancel_out_is_not_silence():
    x = _voice(0.5)
    assert np.allclose(load_audio(np.stack([x, -x], 1)), x)
    assert np.allclose(load_audio(np.stack([x, -0.98 * x], 1)), x)
    assert np.allclose(load_audio(np.stack([x, 0 * x], 1)), x / 2)  # one empty side: the mean is fine


def test_rate_and_samples_in_either_order():
    x = _voice(0.5, 8000)
    assert np.array_equal(load_audio((x, 8000)), load_audio((8000, x)))


def test_audio_over_full_scale_is_scaled_not_cut():
    x = _voice(0.5)
    y = load_audio(x / np.abs(x).max() * 3)
    assert np.abs(y).max() <= 1 and np.corrcoef(x, y)[0, 1] > 0.9999


def test_offset_and_hum_do_not_hide_that_a_recording_is_quiet():
    x = _voice(2) * 0.01
    t = np.arange(len(x)) / 16000
    want = raise_by(x)
    assert want > 10
    assert raise_by(x + 0.05) == pytest.approx(want, rel=0.02)
    assert raise_by(x + np.float32(0.002) * np.sin(2 * np.pi * 50 * t).astype(np.float32)) > want / 2


def test_errors_say_what_to_do(tmp_path):
    (tmp_path / "a.m4a").write_bytes(b"\x00\x00\x00\x20ftypM4A " + bytes(200))
    (tmp_path / "b.wav").write_bytes(b"")
    with pytest.raises(AudioError, match="ffmpeg"):
        load_audio(tmp_path / "a.m4a")
    with pytest.raises(AudioError, match="empty"):
        load_audio(tmp_path / "b.wav")
    with pytest.raises(ValueError, match="silent"):
        ciada.align(np.zeros(16000, np.float32), "hola", "es")


@pytest.mark.parametrize("rate", [8000, 22050, 44100, 48000, 16000])
@pytest.mark.parametrize("size", [128, 441, 1024, 100000])
def test_a_stream_is_the_same_whatever_the_chunks(rate, size):
    x = _voice(1.5, rate)
    s = Stream()
    got = np.concatenate([s.feed(x[i : i + size], rate)[0] for i in range(0, len(x), size)] + [s.finish()])
    whole = load_audio((x, rate))
    assert len(got) == len(whole) and np.abs(got - whole).max() < 1e-6


def test_a_stream_of_integers_kept_as_floats():
    x = (_voice(1) * 32767).astype(np.int16)
    x[:300] = 1  # too quiet to tell at first
    s, out = Stream(), np.zeros(0, np.float32)
    for i in range(0, len(x), 100):
        new, again = s.feed(x[i : i + 100].astype(np.float32))
        out = np.concatenate([out * np.float32(again), new])
    assert np.abs(out - x / 32768).max() < 1e-6


# ---------------------------------------------------------------- languages and text
def test_language_codes_as_people_write_them():
    for given, want in {"en_US": "en", "ENG": "en", "Spanish": "es", "deu": "de", "no": "nb", "zh-CN": "zh", "zh-HK": "yue", "cmn": "zh", " fr ": "fr", "xx": "xx"}.items():
        assert known(given) == want
    for bad, hint in {"jp": "'ja'", "spansh": "'es'", "": "languages", 5: "code"}.items():
        with pytest.raises(ValueError, match=hint):
            known(bad)
    assert set(CODES) == set(ciada.languages())


def test_words_are_cut_where_no_space_is_written():
    assert split("yes—no wait...what a\u200bb") == ["yes", "no", "wait", "what", "a", "b"]
    assert split("x - y 3.5 ... e.g. co-op") == ["x", "y", "3.5", "e.g.", "co-op"]


def test_letters_in_another_dress_and_marks_nobody_sees():
    want = spell(["hello", "mundo"], "es")
    assert spell(["ｈｅｌｌｏ", "𝐦𝐮𝐧𝐝𝐨"], "es") == want
    assert spell(["he\u00adllo", "\u200fmundo\u200e"], "es") == want


def test_joined_words_are_read_a_part_at_a_time():
    assert spell(["zee-eend"], "nl")[0] == spell(["zee"], "nl")[0] + spell(["eend"], "nl")[0]
    assert spell(["한국-일본"], "ko")[0]


def test_text_that_is_no_text_is_refused():
    x = _voice(1)
    for bad in (b"hola", {"a": 1}, 5, ["hola", None], ["hola", " "]):
        with pytest.raises(ValueError):
            ciada.align(x, bad, "es")
    with pytest.raises(ValueError, match="ARPABET"):
        ciada.align(x, sounds=[["HH", "AH0"]])


def _rows(units_, width=127):
    lp = np.full((2 * len(units_) + 1, width), -9.0)
    lp[::2, 0] = 0.0
    lp[np.arange(len(units_)) * 2 + 1, units_] = 0.0
    return lp


def test_several_unreadable_words_each_get_their_own_sounds():
    # two numbers in one sentence: seen from the first, the sounds of the second used to look like errors, and could be given to the first
    from ciada.sounds import symbol, units

    say = lambda t: [units(c)[0] for c in t]
    a, one, b, two, c = "mateko", "sinabuleto", "pim", "dovanketilasu", "zem"
    got = choose.fill_unreadable([list(a), None, list(b), None, list(c)], _rows(say(a + one + b + two + c)), units, symbol)
    assert ["".join(w) for w in got] == [a, one, b, two, c]


def test_unreadable_words_in_a_long_text_do_not_take_minutes():
    import time

    from ciada.sounds import symbol, units

    rng = np.random.default_rng(0)
    alphabet = list("ptkbdgmnszfvlaeiou")
    words = [["".join(rng.choice(alphabet)) for _ in range(5)] for _ in range(4000)]
    lp = _rows([units(s)[0] for w in words for s in w])
    text = [None if k % 100 == 50 else w for k, w in enumerate(words)]
    t = time.perf_counter()
    got = choose.fill_unreadable(text, lp, units, symbol)
    assert time.perf_counter() - t < 20
    assert np.mean([g == w for g, w in zip(got, words)]) > 0.995


# ---------------------------------------------------------------- search
def test_a_sound_does_not_swallow_a_noise():
    T, K, word = 800, 2, [0, 1]
    s = Scores(np.full((K, T), -8.0), np.full((K + 1, T), -8.0), np.full((K, T), -8.0), np.full(T, -0.05))
    s.pause[:400] = -0.3  # two seconds of noise, which a pause does not like
    s.from_pause[0, 400] = s.to_pause[2, 500] = 6.0
    s.change[1, 450] = 8.0
    p = search.decode(s, word)
    assert p.start[0] < 1.0  # what used to come out
    q, _ = search.let_go(s, word, p)
    assert abs(q.start[0] - 2.0) < 0.02 and abs(q.start[1] - 2.25) < 0.02


@pytest.mark.parametrize("n", [1, 2, 3, 4, 7])
def test_a_long_recording_with_few_words(n):
    rng = np.random.default_rng(n)
    words = [list(rng.integers(4, 40, 4)) for _ in range(n)]
    ev = long.Evidence(_rows([u for w in words for u in w]), words)
    assert ev.said.all() and long.pieces(ev)


def test_a_long_recording_with_no_speech_at_all():
    lp = np.full((2000, 127), -9.0)
    lp[:, 0] = 0
    ev = long.Evidence(lp, [[5, 6, 7, 8]] * 10)
    assert not ev.said.any() and not ev.extra


# ---------------------------------------------------------------- output
def test_every_word_said_is_in_the_textgrid():
    words = [Word("a", 0.5, 0.7, sounds=[Sound("a", 0.5, 0.7)]), Word("b", 0.7003, 0.7003, sounds=[Sound("b", 0.7003, 0.7003)]), Word("c", 1.0, 1.0, sounds=[Sound("c", 1.0, 1.0)])]
    grid = Alignment(words, [], 1.0).to_textgrid()
    assert all(grid.count(f'text = "{w}"') == 2 for w in "abc")
    lo = [float(x.split("=")[1]) for x in grid.splitlines() if x.strip().startswith("xmin")][3:]
    hi = [float(x.split("=")[1]) for x in grid.splitlines() if x.strip().startswith("xmax")][3:]
    assert all(b > a for a, b in zip(lo, hi) if (a, b) != (0.0, 1.0)) and max(hi) <= 1.0


def test_command_line_errors_are_one_line(tmp_path, capsys):
    from ciada.__main__ import main, read_text

    assert main([str(tmp_path / "none.wav"), "hola", "es"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("ciada: ") and err.count("\n") == 1
    for code in ("utf-8", "utf-8-sig", "utf-16"):
        (tmp_path / "t.txt").write_text("¿Qué?", encoding=code)
        assert read_text(str(tmp_path / "t.txt")) == "¿Qué?"


def test_align_many_says_what_is_wrong_with_an_item():
    out = ciada.align_many([None, "clip.wav", (np.zeros(4),)], "es", workers=1)
    assert all(isinstance(e, ValueError) and "(audio, text)" in str(e) for e in out)


# ---------------------------------------------------------------- live
def test_live_keeps_no_audio_once_the_text_is_done(monkeypatch):
    live = ciada.Live("hola", "es")
    live.words = [Word("hola", 0.1, 0.4)]
    for _ in range(200):
        assert live.feed(np.zeros(16000, np.float32)) == []
    assert len(live._audio) == 0 and live.duration == 200.0
    assert live.finish() == []


def test_live_goes_through_a_long_chunk_bit_by_bit(monkeypatch):
    live = ciada.Live("hola mundo", "es")
    seen = []
    monkeypatch.setattr(live, "_pass", lambda delay: seen.append(live._total) or [])
    live.feed(np.zeros(16000 * 60, np.float32))
    assert len(seen) > 5 and max(np.diff(seen)) <= 16000 * 10


def test_room_noise_before_anyone_speaks_is_not_made_as_loud_as_speech():
    from ciada.live import raise_live

    noise = np.random.default_rng(0).standard_normal(16000 * 4).astype(np.float32)
    for level in (-80, -60, -45):
        x = noise * np.float32(10 ** (level / 20))
        assert 20 * np.log10(raise_live(x)) + level <= -45 + 0.5
    quiet = np.concatenate([noise[:16000] * 1e-5, _voice(3) * 0.01])  # but a quiet voice is still raised
    assert raise_live(quiet) > 100


def _heard(heard, n, sure=0.9):
    """Log-probabilities of `n` rows in which column 10 is heard in the given rows, and silence elsewhere."""
    p = np.full((n, 127), (1 - sure) / 126, np.float32)
    p[:, 0] = sure
    p[heard, 0], p[heard, 10] = p[0, 1], sure
    return np.log(p)


def test_long_silence_at_the_ends_is_taken_off_and_the_times_moved_back():
    lp = _heard(range(1000, 1200), 2200)  # 44 s, speech from 20 to 24 s
    lp[0, 1] = 5  # the mark that always comes in the first row is no speech
    a, b = aligner._speech_only(lp, 44 * 16000)
    assert 18.9 < a / 16000 <= 19 and 25 <= b / 16000 < 25.1
    assert aligner._speech_only(lp[900:1300], 8 * 16000) == (0, 8 * 16000)  # a little silence stays
    assert aligner._speech_only(_heard([], 500), 10 * 16000) == (0, 10 * 16000)  # nothing heard: nothing cut

    word = Word("a", 1.0, 1.5, sounds=[Sound("a", 1.0, 1.5)])
    r = aligner._finished([word], [(2.0, 3.0)], 44.0, 19.0, 10.0, lp)
    assert (r.words[0].start, r.words[0].sounds[0].end, r.uncovered) == (20.0, 20.5, [(21.0, 22.0)])


def test_a_text_that_does_not_fit_gets_a_warning():
    lp, words = _heard(range(10, 90), 100), [Word("a", 0.2, 1.8, sounds=[Sound("a", 0.2, 1.8)])]
    good, bad = (aligner._finished(words, [], 2.0, 0.0, total, lp) for total in (13.0, 6.0))
    assert good.warning is None and good.fit == pytest.approx(4.0, abs=0.02)
    assert "does not seem to match" in bad.warning and bad.to_dict()["warning"] == bad.warning
    none = aligner._finished([Word("a", 0, 0, [], said=False)], [], 2.0, 0.0, 0.0, lp)
    assert none.fit is None and "none of the text" in none.warning


def test_a_word_at_the_very_edge_of_the_file_starts_and_ends_there():
    lp = np.log(np.full((60, 127), 1e-4, np.float32))
    lp[:, 5] = 0.0
    word = lambda a, b: Word("a", a, b, sounds=[Sound("a", a, b)])
    out = aligner._finished([word(0.021, 0.4), word(0.6, 1.175)], [], 1.2, 0.0, 10.0, lp).words
    assert (out[0].start, out[0].sounds[0].start, out[1].end, out[1].sounds[0].end) == (0.0, 0.0, 1.2, 1.2)
    out = aligner._finished([word(0.05, 0.4), word(0.6, 1.15)], [], 1.2, 0.0, 10.0, lp).words
    assert (out[0].start, out[1].end) == (0.05, 1.15)
