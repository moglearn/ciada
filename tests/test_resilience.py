"""Real files, real text and odd calls: each test is a fault that was found by using the package as a stranger would."""

import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import ciada
from ciada import aligner, long, search
from ciada.aligner import Alignment, Sound, Word, spell, split
from ciada.audio import AudioError, Stream, load_audio, raise_by
from ciada.codes import CODES, known
from ciada.network import Scores
from ciada.sounds import symbol, units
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
    say = lambda t: [units(c)[0] for c in t]
    a, one, b, two, c = "mateko", "sinabuleto", "pim", "dovanketilasu", "zem"
    got = choose.fill_unreadable([list(a), None, list(b), None, list(c)], _rows(say(a + one + b + two + c)), units, symbol)
    assert ["".join(w) for w in got] == [a, one, b, two, c]


def test_unreadable_words_in_a_long_text_do_not_take_minutes():
    import time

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


def test_a_short_word_does_not_spread_over_a_laugh():
    T, word = 300, [0, 1]
    s = Scores(np.full((2, T), -8.0), np.full((3, T), -8.0), np.full((2, T), -8.0), np.full(T, -0.3))
    s.pause[:100] = s.pause[230:] = 0.5  # quiet before the first word and after the second; between them 0.45 s of laughter
    s.from_pause[0, 100] = s.to_pause[1, 120] = s.from_pause[1, 210] = s.to_pause[2, 230] = 6.0
    s.change[1, 210] = 11.0  # a pause between the words costs more here than none
    p = search.decode(s, word)
    assert p.end[0] - p.start[0] > 0.5  # what used to come out: under the 0.8 s that were once needed to look again
    q, _ = search.let_go(s, word, p)
    assert abs(q.end[0] - 0.6) < 0.02 and abs(q.start[1] - 1.05) < 0.02


def test_a_word_is_not_sent_somewhere_else_by_the_second_search(monkeypatch):
    here = search.Path(*(np.zeros(3) for _ in search.Path._fields))._replace(start=np.array([0.0, 0.7, 1.4]), end=np.array([0.7, 1.4, 1.9]), total=0.0)
    there = here._replace(start=np.array([0.0, 3.0, 3.5]), end=np.array([0.4, 3.5, 4.0]))
    monkeypatch.setattr(search, "decode", lambda s, word: there)
    p, _ = search.let_go(Scores(None, None, None, np.zeros(5)), [0, 1, 2], here)
    assert list(p.end) == [0.4, 1.4, 1.9] and list(p.start) == [0.0, 0.7, 1.4]


def test_a_word_held_over_speech_the_text_lacks_may_leave_it(monkeypatch):
    held = search.Path(*(np.zeros(2) for _ in search.Path._fields))._replace(start=np.array([0.0, 0.5]), end=np.array([0.5, 7.0]), total=0.0)
    right = held._replace(start=np.array([7.0, 7.4]), end=np.array([7.4, 7.8]))
    monkeypatch.setattr(search, "decode", lambda s, word: right)
    p, s = search.let_go(Scores(np.zeros((2, 2000)), None, None, np.full(2000, -0.3)), [0, 1], held)
    assert list(p.start) == [7.0, 7.4] and list(p.end) == [7.4, 7.8]


def test_silence_does_not_make_a_text_fit():
    s = Scores(np.zeros((1, 400)), None, None, np.full(400, 0.2))
    path = search.Path(*(np.zeros(1) for _ in search.Path._fields))._replace(start=np.array([0.5]), end=np.array([1.0]), total=70.0)
    assert search.spoken(s, path) == pytest.approx(70.0 - 0.2 * 300)


def test_no_word_begins_or_ends_in_speech_the_text_lacks():
    steps = 400
    s = Scores(np.zeros((3, steps), np.float32), np.zeros((4, steps), np.float32), np.zeros((3, steps), np.float32), np.full(steps, -1.0, np.float32))
    t = search.without(s, [(0.5, 1.5)])
    for name in ("change", "to_pause", "from_pause"):
        x = getattr(t, name)
        assert (x[:, 100:300] == search.SHUT).all() and (x[:, :100] == 0).all() and (x[:, 300:] == 0).all()
    assert (t.pause[100:300] == search.FREE).all() and (getattr(s, "change") == 0).all()  # the scores that were given stay as they are
    assert search.without(s, []) is s


def test_two_words_with_nothing_between_them_stay_together():
    T, word = 200, [0, 1]
    s = Scores(np.full((2, T), -8.0), np.full((3, T), -8.0), np.full((2, T), -8.0), np.full(T, -0.3))
    s.pause[:50] = s.pause[150:] = 0.5
    s.from_pause[0, 50] = s.to_pause[2, 150] = 6.0
    s.change[1, 100] = 6.0
    s.to_pause[1, 96] = s.from_pause[1, 104] = 3.1  # with pauses made free, a gap of 40 ms scores a little better
    p = search.decode(s, word)
    q, _ = search.let_go(s, word, p)
    assert np.array_equal(p.start, q.start) and np.array_equal(p.end, q.end)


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


class _Kills:
    """Takes down the process it arrives in, as a machine out of memory does."""

    def __reduce__(self):
        return os._exit, (1,)


class _Odd(Exception):
    def __init__(self, a, b):  # copying it calls this with one argument
        super().__init__(f"{a} {b}")


class _OnlyHere:
    def __reduce__(self):
        raise TypeError("stays in this process")


def _clips(n):
    wav = _voice(1)
    return [(wav, "hola mundo")] * n


def test_a_file_that_kills_its_process_fails_alone():
    items = _clips(9)
    items[4] = (_Kills(), "hola")
    items[7] = (_OnlyHere(), "hola")
    out = ciada.align_many(items, "es", workers=2)
    assert [k for k, r in enumerate(out) if isinstance(r, Exception)] == [4, 7]
    assert "died" in str(out[4]) and "stays in this process" in str(out[7])


class _Sleeps:
    """Keeps the process it arrives in busy for a while."""

    def __reduce__(self):
        return time.sleep, (3,)


def test_a_process_that_dies_while_audio_is_on_its_way_to_it_stops_nothing(tmp_path):
    code = """if 1:
        import sys, numpy as np, ciada
        sys.path.insert(0, sys.argv[1])
        from test_resilience import _Kills, _Sleeps
        if __name__ == "__main__":
            late = (np.zeros(400_000, "float32"), "hola")  # more than a pipe holds, and nobody is left to take it
            print([str(r) for r in ciada.align_many([(_Sleeps(), "hola"), (_Kills(), "hola"), late, late], "es", workers=2)])
    """
    script = tmp_path / "script.py"
    script.write_text(code)
    out = subprocess.run([sys.executable, str(script), os.path.dirname(__file__)], capture_output=True, text=True, timeout=100)
    assert "died" in out.stdout, out.stderr


def test_align_each_takes_a_few_items_at_a_time_and_can_be_left_early(monkeypatch):
    monkeypatch.setattr("ciada.many.KEPT", 2)  # results per worker that may wait for the first
    taken = []

    def items():
        for k, item in enumerate(_clips(1000)):
            taken.append(k)
            yield item

    results = ciada.align_each(items(), "es", workers=2)
    assert [w.text for w in next(results).words] == ["hola", "mundo"] and len(taken) <= 4
    results.close()
    assert len(taken) <= 4


def test_a_slow_recording_does_not_hold_up_those_after_it():
    taken = []

    def items():
        yield _Sleeps(), "hola"
        for k, item in enumerate(_clips(30)):
            taken.append(k)
            yield item

    results = list(ciada.align_each(items(), "es", workers=2))
    assert isinstance(results[0], Exception) and [w.text for r in results[1:] for w in r.words] == ["hola", "mundo"] * 30
    taken.clear()
    results = ciada.align_each(items(), "es", workers=2)
    next(results)
    assert len(taken) > 4
    results.close()


def test_how_many_recordings_at_a_time(monkeypatch):
    from ciada import many

    for cores, at_once in ((1, 1), (2, 1), (4, 4), (12, 12), (64, 16)):
        monkeypatch.setattr(many.os, "sched_getaffinity", lambda _, cores=cores: range(cores), raising=False)
        assert many._workers(range(1000), None) == at_once
    assert many._workers(range(3), None) == 3 and many._workers(range(1000), 5) == 5


def test_align_many_gives_results_in_the_order_of_the_recordings():
    seconds = [1.0, 3.0, 1.5, 2.5, 2.0, 1.2, 2.8]
    out = ciada.align_many([(_voice(s), "hola mundo") for s in seconds], "es", workers=2)
    assert [round(r.duration, 1) for r in out] == seconds


def test_ciada_loads_where_there_are_no_processes():
    code = "import sys; sys.modules['multiprocessing'] = sys.modules['concurrent.futures.process'] = None; import ciada; print(ciada.align_each)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).returncode == 0


def test_an_exception_that_cannot_be_copied_is_put_into_words():
    from ciada.many import _portable

    assert str(_portable(_Odd("no", "luck"))) == "_Odd: no luck" and isinstance(_portable(ValueError("x")), ValueError)


# ---------------------------------------------------------------- live
def test_live_keeps_no_audio_once_the_text_is_done():
    live = ciada.Live("hola", "es")
    live._final([Word("hola", 0.1, 0.4)])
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


def test_speech_that_noise_hides_from_the_speech_model_is_not_taken_off(monkeypatch):
    """In loud noise it was sure of one word in the middle only, and the rest of a sentence of 15 seconds was cut off as silence."""
    wav, seen = _voice(12), []
    monkeypatch.setattr(aligner, "_speech_only", lambda lp, n, mel=None: seen.append(n) or (32000, 72000))
    many = ciada.align((wav, 16000), [str(k) for k in range(20)], sounds=[["m", "a", "l", "i"]] * 20)
    assert many.words[0].start < 2 and many.words[-1].end > 4.5  # 80 sounds do not fit in 2.5 s
    few = ciada.align((wav, 16000), ["a", "b"], sounds=[["m", "a"], ["l", "i"]])
    assert few.words[0].start >= 2 and few.words[-1].end <= 4.5 and len(seen) == 2


def test_sounds_imagined_in_a_hiss_do_not_count_as_speech():
    lp = _heard(range(100, 200), 2200)  # 44 s, speech from 2 to 4 s
    mel = np.random.default_rng(0).normal(3, 0.1, (8800, 40)).astype(np.float32)
    mel[400:800] += 5
    whole, cut = 44 * 16000, aligner._speech_only(lp, 44 * 16000, mel)
    assert cut[1] < 5.1 * 16000
    unsure = _heard([700, 1500, 2100], 2200, 0.4)
    lp[[700, 1500, 2100]] = unsure[[700, 1500, 2100]]
    assert aligner._speech_only(lp, whole)[1] > 40 * 16000 and aligner._speech_only(lp, whole, mel) == cut
    for change in ("sure", "loud", "several"):  # but a lone word far behind is one
        p, m = lp.copy(), mel.copy()
        if change == "sure":
            p[2100] = _heard([0], 1, 0.6)[0]
        elif change == "loud":
            m[8400:8412] += 2
        else:
            p[[2085, 2115]] = unsure[2100]
        assert aligner._speech_only(p, whole, m)[1] > 42 * 16000, change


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


def test_a_mistyped_file_name_is_not_taken_for_the_text(tmp_path, capsys):
    from ciada.__main__ import main, text_of

    sf = pytest.importorskip("soundfile")
    sf.write(tmp_path / "a.wav", _voice(1.0), 16000)
    assert main([str(tmp_path / "a.wav"), str(tmp_path / "scirpt.txt"), "en"]) == 1
    assert "scirpt.txt" in capsys.readouterr().err
    assert text_of("read the file notes.txt") == "read the file notes.txt"


@pytest.mark.parametrize("sounds", [["uːt"], ["h", "ə"], "hə", 5])
def test_sounds_that_are_not_a_list_for_each_word_are_refused(sounds):
    with pytest.raises(ValueError, match="list of IPA strings per word"):
        ciada.align(_voice(1.0), sounds=sounds)


def test_a_rate_of_zero_is_refused():
    with pytest.raises(ValueError):
        load_audio(_voice(0.5), 0)


def test_no_empty_interval_after_a_word_that_ends_with_the_file():
    for samples in range(16000, 16100, 7):
        end = samples / 16000
        grid = Alignment([Word("a", 0.5, round(end, 4), sounds=[Sound("a", 0.5, round(end, 4))])], [], end).to_textgrid()
        times = [line.split("=")[1].strip() for line in grid.splitlines() if line.strip().startswith(("xmin", "xmax"))]
        assert all(a != b for a, b in zip(times[::2], times[1::2])), samples


def test_an_english_word_is_read_the_same_whatever_else_is_in_the_text():
    from ciada.letters import default

    m = default()
    rows = [["c", "a", "t"], list("international"), ["d", "o", "g"], ["a"]]
    whole = [(0, len(row)) for row in rows]
    for row, own, together in zip(rows, whole, m._log_probs(rows, whole, 0)):
        alone = m._log_probs([row], [own], 0)[0]
        assert np.allclose(alone, together, atol=1e-4)
        part = (len(row) // 3, len(row) // 3 + 1)  # only one letter asked for: the others still count
        assert np.allclose(m._log_probs([row], [part], 0)[0], alone[slice(*part)], atol=1e-4)


def test_silence_gets_the_same_floor_however_the_audio_is_cut_up(monkeypatch):
    from ciada import audio

    x = _voice(3.0)
    x[8000:24000] = 0
    whole = audio.with_floor(x)
    assert not x[8000:24000].any() and np.square(whole[8000:24000]).mean() > 0  # the caller's audio is not touched
    assert np.array_equal(whole[:8000], x[:8000])
    monkeypatch.setattr(audio, "_BLOCK", 1600)
    assert np.array_equal(whole, audio.with_floor(x))


@pytest.mark.parametrize("n", [1, 3, 14])
def test_an_unread_passage_at_either_end_of_a_long_text_is_left_out(n):
    rng = np.random.default_rng(n)
    words = [list(rng.integers(4, 40, 4)) for _ in range(60)]
    for text, said in ((words + [[50, 51, 52, 53]] * n, [True] * 60 + [False] * n), ([[50, 51, 52, 53]] * n + words, [False] * n + [True] * 60)):
        ev = long.Evidence(_rows([u for w in words for u in w]), text)
        ev.said[:] = said
        ev.blocks = [(60, 60 + n)] if said[0] else [(0, n)]
        cost = lambda f0, f1, part: 10.0 * sum(w[0] < 50 for w in part) - 40.0 * sum(w[0] >= 50 for w in part)
        long.refine(ev, text, cost)
        assert list(ev.said) == said


def test_a_broken_sample_does_not_set_the_level_of_live_audio():
    for broken in (np.inf, -np.inf, 1e30, np.nan):
        x = _voice(0.5)
        x[100] = broken
        stream = Stream()
        out, again = stream.feed(x, 16000)
        assert again == 1.0 and np.isfinite(out).all() and np.allclose(np.delete(out, 100), np.delete(x, 100))


def test_align_each_gives_back_what_it_took_before_the_source_failed():
    def source():
        yield "not an item"
        yield "nor this"
        raise KeyError("disk gone")

    got = []
    with pytest.raises(KeyError, match="disk gone"):
        for r in ciada.align_each(source(), "en", workers=2):
            got.append(r)
    assert len(got) == 2 and all(isinstance(r, ValueError) for r in got)


def test_a_damaged_model_file_says_so(tmp_path):
    from ciada import models

    (tmp_path / "speech.onnx").write_bytes(b"not a model")
    with pytest.raises(models.ModelError, match="damaged"):
        models.session(str(tmp_path / "speech.onnx"))


def test_the_runtime_is_told_not_to_report_usage():
    code = "import os, ciada.models as m\ntry: m.session('none')\nexcept m.ModelError: print(os.environ['ORT_DISABLE_TELEMETRY'])"
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True).stdout.strip() == "1"


def test_an_output_that_cannot_be_written_is_refused_before_the_work(tmp_path, capsys):
    from ciada.__main__ import main

    sf = pytest.importorskip("soundfile")
    audio, script = tmp_path / "a.wav", tmp_path / "words.txt"
    sf.write(audio, _voice(1.0), 16000)
    script.write_text("hello", encoding="utf-8")
    assert main([str(audio), str(script), "en", "-o", str(script)]) == 1
    assert script.read_text(encoding="utf-8") == "hello" and "being read" in capsys.readouterr().err
    assert main([str(audio), "hello", "en", "-o", str(tmp_path / "none" / "a.srt")]) == 1
    assert "no folder" in capsys.readouterr().err


def test_a_script_of_any_name_is_read(tmp_path):
    from ciada.__main__ import text_of

    for name in ("my words.txt", "words.md"):
        (tmp_path / name).write_text("hello there", encoding="utf-8")
        assert text_of(str(tmp_path / name)) == "hello there"


def test_words_read_from_the_lines_of_a_file():
    from ciada.aligner import words_of

    assert words_of(["one\n", " two  parts\r\n"], "en") == ["one", "two parts"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no pipes with a name here")
def test_audio_is_read_from_a_pipe_and_from_a_name_out_of_an_array(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    file, pipe = tmp_path / "a.wav", tmp_path / "pipe"
    soundfile.write(file, np.sin(np.arange(16000) / 9) / 3, 16000)
    want = load_audio(file)
    os.mkfifo(pipe)
    writer = threading.Thread(target=lambda: pipe.write_bytes(file.read_bytes()), daemon=True)
    writer.start()
    assert np.array_equal(load_audio(pipe), want)
    writer.join()
    assert np.array_equal(load_audio(np.array([str(file)])[0]), want)
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path)
