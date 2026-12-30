"""The parts of the aligner that need no model files: audio, sounds, the search, the long-recording line-up."""

import numpy as np
import pytest

import ciada
from ciada import check, long, network, search, speech
from ciada.aligner import _monotone, split
from ciada.audio import AudioError, load_audio, raise_by
from ciada.network import Scores
from ciada.sounds import describe, symbol, unit_table, units
from ciada.speech import STEP


# ---------------------------------------------------------------- audio
def test_load_audio_accepts_arrays_and_rates():
    x = np.sin(np.arange(8000) / 10).astype(np.float32)
    assert load_audio(x).shape == (8000,)
    assert len(load_audio((x, 8000))) == 16000  # resampled to 16 kHz
    assert abs(load_audio((x * 32767).astype(np.int16)).max() - x.max()) < 1e-3
    assert load_audio(np.stack([x, x], 1)).shape == (8000,)  # stereo to mono


def test_load_audio_refuses_nonsense():
    with pytest.raises(AudioError):
        load_audio(None)
    with pytest.raises(AudioError):
        load_audio((np.zeros(10), 5))
    with pytest.raises(FileNotFoundError):
        load_audio("no/such/file.wav")


# ---------------------------------------------------------------- sounds
def test_describe_and_units():
    assert describe("a").shape == describe(None).shape == describe("tʃ").shape
    assert describe(None)[-1] == 1 and describe("a")[-1] == 0
    assert len(units("tʃ")) == 2 and len(units("a")) == 1
    assert units("ʧ") == units("tʃ")  # one sound written two ways
    assert describe("aː")[: len(describe("a")) - 16].tolist() == describe("a")[: len(describe("a")) - 16].tolist()  # length is a mark
    assert not np.array_equal(describe("aː"), describe("a"))
    assert describe("?")[-2] == 1  # no known symbol in it
    assert symbol(units("a")[0]) == "a" and symbol(0) is None


# ---------------------------------------------------------------- search
def _scores(steps, changes, word, pause=0.0):
    """Scores that put sound k's start at step changes[k], with a free pause before the first sound and after the last."""
    K = len(changes)
    s = np.full((K, steps), -20.0)
    for k, t in enumerate(changes):
        s[k, t] = 10.0
    to_pause = np.full((K + 1, steps), -20.0)
    to_pause[K, steps - 20] = 10.0  # the last sound ends 20 steps before the end
    from_pause = s.copy()
    return Scores(s, to_pause, from_pause, np.full(steps, pause))


def test_decode_puts_edges_where_the_scores_point():
    word = [0, 0, 1]
    s = _scores(200, [20, 60, 110], word)
    p = search.decode(s, word)
    assert np.allclose(p.start, np.array([20, 60, 110]) * STEP, atol=1e-3)
    assert np.allclose(p.end, np.array([60, 110, 180]) * STEP, atol=1e-3)
    assert (p.sure > 0.99).all() and (p.start_spread < 0.001).all()
    assert abs(p.total - search.total(s, word)) < 1e-6


def test_decode_reports_an_unsure_edge():
    word = [0, 1]
    s = _scores(300, [20, 100], word)
    s.change[1, 100] = s.from_pause[1, 100] = -20.0
    s.change[1, 80] = s.change[1, 160] = 10.0  # two equally good places for the second sound
    p = search.decode(s, word)
    assert p.start_spread[1] > 0.1 and p.sure[1] < 0.6
    assert check.ranges(p.start_spread[1])[1] > check.ranges(p.start_spread[0])[1]


def test_sound_lengths_leave_clear_edges_alone_and_settle_unclear_ones():
    word, sounds = [0, 0, 1], ["m", "a", "s"]
    s = _scores(200, [20, 40, 60], word)
    p = search.decode(s, word)
    q = search.with_lengths(s, word, sounds, p)
    assert np.allclose(p.start, q.start, atol=2e-3)

    word, sounds = [0, 0, 0], ["m", "a", "n"]
    s = _scores(120, [20, 40, 60], word)
    s.change[2, 60] = -20.0
    s.change[2, 57] = s.change[2, 95] = 10.0  # equally good, but one leaves a very long vowel and a very short "n"
    p = search.decode(s, word)
    q = search.with_lengths(s, word, sounds, p)
    assert abs(q.start[2] - 57 * STEP) < 0.01
    assert (q.start_spread == p.start_spread).all()  # margins stay those of the plain search


def test_decode_gives_up_when_the_audio_is_too_short():
    word = list(range(10))
    assert search.decode(_scores(40, list(range(2, 12)), word), word) is not None
    s = Scores(np.zeros((10, 6)), np.zeros((11, 6)), np.zeros((10, 6)), np.zeros(6))
    assert search.decode(s, word) is None


def test_open_search_stops_where_the_audio_does():
    word = [0, 0, 1]
    s = _scores(200, [20, 60, 110], word)
    whole = search.decode_open(s, word)
    assert np.allclose(whole.start, np.array([20, 60, 110]) * STEP, atol=1e-3) and (whole.started > 0.99).all()
    assert whole.ended[0] > 0.99 and whole.ended[1] > 0.99
    # the same recording cut off after 90 steps: the third sound has not been said yet
    cut = Scores(s.change[:, :90].copy(), np.full((4, 90), -20.0), s.from_pause[:, :90].copy(), s.pause[:90].copy())
    part = search.decode_open(cut, word)
    assert np.allclose(part.start[:2], np.array([20, 60]) * STEP, atol=1e-3)
    assert part.started[1] > 0.99 and part.ended[0] > 0.99 and part.started[2] < 0.01 and part.ended[1] < 0.01


def test_open_search_does_not_run_ahead_on_scores_that_favor_any_change():
    word = list(range(6))
    s = Scores(np.full((6, 16), 1.0), np.full((7, 16), -20.0), np.full((6, 16), 1.0), np.zeros(16))
    assert search.decode_open(s, word, penalty=0.0).started.sum() > 5  # left alone, every sound is squeezed in
    assert search.decode_open(s, word).started.sum() < 1.0


def _every_alignment(s, word):
    """[(score, starts, ends)] of all alignments, written out one by one."""
    K, T = s.change.shape
    begins = [k == 0 or word[k] != word[k - 1] for k in range(K)] + [True]
    out = []

    def sound(k, t, z, starts, ends):  # sound k is held from step t on
        if k == K - 1:
            out.append((z, starts, ends + [T]))
        for u in range(t + 1, T):
            if k + 1 < K:
                sound(k + 1, u, z + s.change[k + 1, u], starts + [u], ends + [u])
            if begins[k + 1]:
                pause(k + 1, u, z + s.to_pause[k + 1, u], starts, ends + [u])

    def pause(k, t, z, starts, ends):
        z = z + s.pause[t]
        for u in range(t + 1, T):
            if k < K:
                sound(k, u, z + s.from_pause[k, u], starts + [u], ends)
            z = z + s.pause[u]
        if k == K:
            out.append((z, starts, ends))

    sound(0, 0, 0.0, [0], [])
    pause(0, 0, 0.0, [], [])
    return out


def _made_up(rng, K, T, pause=0.3):
    return Scores(*(rng.normal(-1, 3, (n, T)) for n in (K, K + 1, K)), rng.normal(0, pause, T))


def test_the_search_weighs_every_alignment():
    rng = np.random.default_rng(0)
    for word in ([0, 0, 1], [0, 1, 1], [0, 0, 0], [0, 1, 2]):
        s = _made_up(rng, 3, 9)
        weights = np.array([z for z, _, _ in _every_alignment(s, word)])
        assert abs(np.logaddexp.reduce(weights) - search.total(s, word)) < 1e-9
        assert abs(search.decode(s, word).total - search.total(s, word)) < 1e-9


def test_steps_with_no_weight_to_speak_of_may_be_left_out():
    rng = np.random.default_rng(2)
    word = [0, 0, 1, 1, 1, 2, 3, 3]
    for steps, noise in ((60, 0.3), (1500, 0.3), (1500, 3.0)):  # the last with pauses whose sums need more than one stretch
        s = _made_up(rng, len(word), steps, noise)
        s.pause[steps // 3 : steps // 2] += noise
        whole, part = search._solve(s, word, cut=0.0)[0], search.decode(s, word)
        again = search.decode(search.weighed(s, word), word)
        for x, y, z in zip(whole, part, again):
            assert np.allclose(x, y, rtol=1e-12, atol=1e-11) and np.array_equal(y, z)


def test_lengths_are_weighed_right_however_far_the_scores_spread():
    """A long loud pause costs thousands, and one exponent holds about 700: what lies behind it must not all look alike."""
    changes, word = [20, 40, 60, 80, 1680, 1700, 1720, 1740], [0, 0, 0, 0, 1, 1, 1, 1]
    s = _scores(1800, changes, word)
    s.to_pause[4, 100] = 10.0  # the first word ends here, and nobody speaks for 7.9 seconds
    for x in (s.change, s.to_pause, s.from_pause):
        x[x < 0] = -9000.0  # nowhere else does anything change
    s.pause[100:1680] = -5.0
    q = search.with_lengths(s, word, ["a"] * 8, search.decode(s, word))  # the plain search holds the last sound instead, but none lasts so long
    assert np.allclose(q.start, np.array(changes) * STEP, atol=0.02)
    assert np.allclose(q.end, np.array([40, 60, 80, 100, 1700, 1720, 1740, 1780]) * STEP, atol=0.02)


def test_long_silences_do_not_overflow_the_search():
    word = [0, 0, 1, 1, 2]
    at = [100, 160, 6000, 6100, 11900]
    s = _scores(12000, at, word)
    quiet = np.full(12000, -0.35, np.float32)
    for a, b in ((0, 100), (300, 6000), (6200, 11900)):
        quiet[a:b] = 0.35  # worth e^4000 in all
    to_pause = s.to_pause.copy()
    to_pause[1:3, [300, 6200]] = 5.0
    to_pause[4, 6200] = to_pause[2, 300] = 5.0
    p = search.decode(s._replace(pause=quiet, to_pause=to_pause), word)
    assert np.isfinite(p.total) and np.allclose(p.start, np.array(at) * STEP, atol=2e-3)


def test_leaving_words_out_is_the_same_as_doing_it_in_full():
    rng = np.random.default_rng(1)
    T, pause = 80, rng.normal(0, 0.3, 80)
    seen: dict = {}

    def row(*key):  # like the networks: a score depends on two sounds on either side
        if key not in seen:
            seen[key] = rng.normal(-1, 3, T)
        return seen[key]

    def score(sounds, word):
        x = [None, None, *sounds, None, None]
        K = len(sounds)
        first = [bool(k == 0 or word[k] != word[k - 1]) for k in range(K)]
        return Scores(np.stack([row("c", *x[k : k + 4], first[k]) for k in range(K)]), np.stack([row("t", *x[k : k + 3]) for k in range(K + 1)]),
                      np.stack([row("f", *x[k + 1 : k + 4]) for k in range(K)]), pause)  # fmt: skip

    for sounds, word in (("abcdefg", [0, 0, 1, 2, 2, 2, 3]), ("abacab", [0, 1, 1, 2, 3, 3]), ("ab", [0, 1])):
        path, lost = search.decode_without(score, sounds, word, longest=2)
        assert len(lost) == (word[-1] + 1) + (word[-1] if word[-1] > 1 else 0)
        for (i, j), x in lost.items():
            rest = [k for k in range(len(sounds)) if not i <= word[k] < j]
            w = [word[k] for k in rest]
            assert abs(path.total - search.total(score([sounds[k] for k in rest], w), w) - x) < 1e-9


def test_open_search_takes_the_likelier_of_two_places_not_a_point_between_them():
    s = _scores(200, [20, 60, 110], [0, 0, 1])
    s.change[1, 60], s.change[1, 90] = 10.0, 9.0
    p = search.decode_open(s, [0, 0, 1])
    assert abs(p.start[1] - 60 * STEP) < 0.01


def test_pieces_are_cut_where_the_audio_is_quiet():
    """Row r of the speech model hears what is around r * 0.02 + 0.035 s."""
    assert long._between(100, 120, 1000) == 112  # 2.24 s, halfway between 2.035 and 2.435
    assert long._between(998, 999, 1000) == 999


def test_live_refuses_what_it_cannot_read_before_loading_anything():
    with pytest.raises(ValueError):
        ciada.Live("", "es")
    with pytest.raises(ValueError):
        ciada.Live("hola mundo")
    with pytest.raises(ValueError):
        ciada.Live("hola 你", "es")
    with pytest.raises(ValueError):
        ciada.Live("hola", "es", sounds=[["o"], ["l"]])
    live = ciada.Live("hola mundo", "es")
    assert live.position == 0 and live.words == [] and live.duration == 0.0


def test_monotone_keeps_times_in_order():
    start, end = _monotone(np.array([0.1, 0.5, 0.4]), np.array([0.6, 0.45, 0.9]))
    assert (np.diff(start) >= 0).all() and (end >= start).all() and (end[:-1] <= start[1:]).all()


def test_ranges_grow_with_spread():
    r = [check.ranges(x) for x in (0.001, 0.01, 0.05)]
    assert r[0][1] < r[1][1] < r[2][1] and all(a <= b <= c for a, b, c in r)


# ---------------------------------------------------------------- text
def test_split():
    assert split("Hola, ¿qué tal?") == ["Hola,", "¿qué", "tal?"]
    assert split("a - b") == ["a", "b"]
    assert split("你好，世界", "zh") == ["你", "好，", "世", "界"]


def test_punctuation_against_a_word_does_not_stop_it_being_read():
    from ciada.aligner import bare
    from ciada.text import sounds_for

    assert [bare(w) for w in ["Вас,", "(año)", "l'été.", "«ہے۔", "...", "well-known!"]] == ["Вас", "año", "l'été", "ہے", "...", "well-known"]
    assert sounds_for([bare("año.")], "es") == sounds_for(["año"], "es") != [None]


def test_thai_is_cut_into_words():
    pytest.importorskip("pythainlp")
    assert split("เขารู้สึกดูถูกว่าพวกเขาไม่รู้จักเขา", "th") == ["เขา", "รู้สึก", "ดูถูก", "ว่า", "พวกเขา", "ไม่", "รู้จัก", "เขา"]
    assert split("คุณคิดว่า ฉันฟัง ?", "th") == ["คุณ", "คิด", "ว่า", "ฉัน", "ฟัง"]


def test_align_refuses_before_loading_anything():
    x = np.zeros(16000, np.float32)
    with pytest.raises(ValueError, match="shorter"):
        ciada.align(x[:100], "hola", "es")
    with pytest.raises(ValueError, match="no words"):
        ciada.align(x, "", "es")
    with pytest.raises(ValueError, match="language"):
        ciada.align(x, "hola")
    with pytest.raises(ValueError, match="one non-empty list"):
        ciada.align(x, "hola amigo", sounds=[["o", "l", "a"]])


# ---------------------------------------------------------------- long recordings
def _rows(units_in_order, each=3, gap=1):
    """Log probabilities whose best unit per row spells the given units, with `gap` rows of silence between them."""
    rows = []
    for u in units_in_order:
        rows += [u] * each + [0] * gap
    lp = np.full((len(rows), 127), -10.0)
    lp[np.arange(len(rows)), rows] = 0.0
    return lp


def _words(rng, n, lo=3, hi=6):
    return [list(rng.integers(4, 60, rng.integers(lo, hi))) for _ in range(n)]


def test_match_finds_the_common_order():
    rng = np.random.default_rng(0)
    a = list(rng.integers(4, 40, 3000))
    b = a[:1000] + list(rng.integers(4, 40, 200)) + a[1000:]
    pairs = long.match(a, b)
    assert len(pairs) > 2900 and all(a[i] == b[j] for i, j in pairs)
    assert all(x[0] < y[0] and x[1] < y[1] for x, y in zip(pairs, pairs[1:]))


def _often_misheard(rng, sounds, share):
    """The sounds with this share of them replaced by any other."""
    return [int(rng.integers(4, 60)) if rng.random() < share else int(s) for s in sounds]


def _length_of_shared(a, b):
    """Longest common subsequence of a with every prefix of b, the plain way."""
    row = [0] * (len(b) + 1)
    for x in a:
        before = row[:]
        for j, y in enumerate(b, 1):
            row[j] = before[j - 1] + 1 if x == y else max(before[j], row[j - 1])
    return row


def test_shared_counts_like_the_plain_table():
    rng = np.random.default_rng(3)
    for n, m in ((1, 1), (7, 8), (40, 64), (90, 65), (30, 200)):
        a, b = rng.integers(0, 6, n).tolist(), rng.integers(0, 6, m).tolist()
        assert long._shared(a, b).tolist() == _length_of_shared(a, b)


@pytest.mark.parametrize("share", [0.0, 0.3])
@pytest.mark.parametrize("copies, length", [(2, 6000), (3, 6000), (100, 150)])  # a chapter read twice, a file played three times, a drill
def test_match_keeps_repeats_in_their_order(copies, length, share):
    rng = np.random.default_rng(copies)
    text = rng.integers(4, 60, length).tolist() * copies
    pairs = long.match(_often_misheard(rng, text, share), text)
    assert len(pairs) > (1 - share) * 0.97 * len(text)
    assert np.mean([i == j for i, j in pairs]) > 0.97


def test_one_anchor_alone_does_not_decide():
    rng = np.random.default_rng(5)
    chapter = rng.integers(4, 60, 6000).tolist()
    text = chapter * 2
    heard = _often_misheard(rng, text, 0.3)
    text[1000:1008] = heard[7000:7008] = [61, 62, 63, 64, 65, 66, 67, 68]  # once on each side, and in the wrong copy
    pairs = long.match(heard, text)
    assert np.mean([i == j for i, j in pairs]) > 0.97 and len(pairs) > 0.65 * len(text)


def test_one_gap():
    a = list("abcdefghij")
    assert long.one_gap(a, list("abcde") + list("XYZWQ") + list("fghij")) == (5, 10)


def test_a_gap_at_the_end_is_likelier_than_one_that_splits_the_text():
    a = list("abcdefghij")
    b = list("abcdefgxxx") + list("QRSTUVWQRSTUVW") + list("hij")  # the last three were misheard, and occur by chance far behind
    assert long.one_gap(a, b, back=True) == (10, len(b))
    assert long.one_gap(a[::-1], b[::-1], front=True) == (0, len(b) - 10)


@pytest.mark.parametrize("share", [0.25, 0.55])  # misheard: an ordinary voice, and one that is hard to make out
@pytest.mark.parametrize("before, behind", [(0, 0), (0, 2500), (2500, 0), (1200, 1200)])
def test_a_short_text_is_matched_where_it_was_said(before, behind, share):
    rng = np.random.default_rng(before + 1)
    text = rng.integers(4, 34, 90).tolist()
    around = [rng.integers(4, 34, n).tolist() for n in (before, behind)]
    pairs = long.match(around[0] + _often_misheard(rng, text, share) + around[1], text)
    assert np.mean([i - before == j for i, j in pairs]) > (0.9 if share < 0.5 else 0.8) and len(pairs) > (1 - share) * 0.8 * len(text)


@pytest.mark.parametrize("where", ["behind", "before"])
def test_other_speech_beside_a_short_text_is_found(where):
    rng = np.random.default_rng(4)
    words, other = _words(rng, 14), _words(rng, 500)
    ev = long.Evidence(_rows([u for w in (words + other if where == "behind" else other + words) for u in w]), words)
    n = sum(map(len, other))
    assert ev.said.all() and [j - i for i, j in ev.extra] == [n]
    assert ev.extra[0][1] == len(ev.heard) if where == "behind" else ev.extra[0][0] == 0


def test_an_exact_text_raises_no_flags():
    rng = np.random.default_rng(1)
    words = _words(rng, 300)
    ev = long.Evidence(_rows([u for w in words for u in w]), words)
    assert ev.said.all() and not ev.blocks and not ev.extra and ev.matched > 0.99
    cut = long.pieces(ev)
    assert [w for _, _, ws in cut for w in ws] == list(range(300))
    assert all(a < b for a, b, _ in cut) and all(x[1] == y[0] for x, y in zip(cut, cut[1:]))


def test_a_passage_never_said_is_found():
    rng = np.random.default_rng(2)
    words = _words(rng, 300)
    text = words[:120] + _words(rng, 30) + words[120:]
    ev = long.Evidence(_rows([u for w in words for u in w]), text)
    assert ev.blocks and abs(ev.blocks[0][0] - 120) <= 2 and abs(ev.blocks[0][1] - 150) <= 2
    assert ev.said[:115].all() and ev.said[155:].all() and not ev.said[123:147].any()
    assert not ev.extra


def test_speech_the_text_does_not_cover_is_found():
    rng = np.random.default_rng(3)
    words = _words(rng, 300)
    text = words[:120] + words[150:]
    ev = long.Evidence(_rows([u for w in words for u in w]), text)
    assert ev.said.all() and len(ev.extra) == 1
    start, end = ev.uncovered()[0]
    before = sum(len(w) for w in words[:120]) * 4 * 0.02
    after = sum(len(w) for w in words[:150]) * 4 * 0.02
    assert abs(start - before) < 1.0 and abs(end - after) < 1.0


def test_refine_overrules_a_passage_the_model_wants_kept():
    rng = np.random.default_rng(2)
    words = _words(rng, 300)
    text = words[:120] + _words(rng, 30) + words[120:]
    sounds = [["a"] * len(w) for w in text]
    ev = long.Evidence(_rows([u for w in words for u in w]), text)
    long.refine(ev, sounds, lambda f0, f1, part: -100.0 * abs(sum(map(len, part)) - 1e6))  # a model that wants every word
    assert ev.said.all()


def _misheard(rng, units_in_order, share=0.3, lo=4, hi=24):
    """The same units with a share of them replaced, as a speech model would on a hard voice."""
    return [int(rng.integers(lo, hi)) if rng.random() < share else u for u in units_in_order]


def test_a_long_passage_is_found_whole_on_a_poorly_recognized_voice():
    # few different sounds and many recognition errors: the passage finds chance partners in the audio
    rng = np.random.default_rng(4)
    words = [list(rng.integers(4, 24, rng.integers(3, 6))) for _ in range(900)]
    passage = [list(rng.integers(4, 24, rng.integers(3, 6))) for _ in range(200)]
    text = words[:400] + passage + words[400:]
    ev = long.Evidence(_rows(_misheard(rng, [u for w in words for u in w])), text)
    flagged = ~ev.said
    assert flagged[405:595].all() and flagged[:390].sum() + flagged[610:].sum() <= 5
    assert not ev.extra


def test_a_long_stretch_of_missing_text_is_found_on_a_poorly_recognized_voice():
    rng = np.random.default_rng(5)
    words = [list(rng.integers(4, 24, rng.integers(3, 6))) for _ in range(900)]
    text = words[:400] + words[600:]
    ev = long.Evidence(_rows(_misheard(rng, [u for w in words for u in w])), text)
    assert len(ev.extra) == 1 and ev.said.sum() >= len(text) - 5
    start, end = ev.uncovered()[0]
    before = sum(len(w) for w in words[:400]) * 4 * 0.02
    after = sum(len(w) for w in words[:600]) * 4 * 0.02
    assert abs(start - before) < 3.0 and abs(end - after) < 3.0


def test_symbols_the_text_and_the_speech_model_write_differently_are_brought_together():
    table = unit_table()
    (wu,), (u,), (a,), (k,) = units("ɯ"), units("u"), units("a"), units("k")
    heard_units = [k, u, a, k, a, u] * 20
    text_units = [k, wu, a, k, a, wu] * 20
    assert long.written_differently(heard_units, text_units, table) == {wu: u}
    assert long.written_differently(heard_units, heard_units, table) == {}
    words = [text_units[i : i + 3] for i in range(0, len(text_units), 3)]
    assert long.Evidence(_rows(heard_units), words, table).matched > 0.99


# ---------------------------------------------------------------- letter model
def test_letters_of_a_word():
    from ciada.letters import letters

    assert letters("Don't!") == ["d", "o", "n", "t"]
    assert letters("’Don’t!'", apostrophe=True) == ["d", "o", "n", "'", "t"]
    assert letters("42") == []
    assert len(letters("한")) == 3  # a Korean syllable is split into its parts


def test_languages_lists_rule_readers_and_the_letter_model():
    codes = ciada.languages()
    assert "en" in codes and "es" in codes and "zh" in codes and list(codes) == sorted(codes)


def test_letter_model_reads_english():
    from ciada.letters import default

    read = default().read(["The", "cat", "sat", "7", "times"], "en")
    assert read[3] is None and read[1] == ["k", "æ", "t"] and all(r for i, r in enumerate(read) if i != 3)
    read = default().read(["we're", "were", "by", "the"], "en")
    assert read[0] != read[1] and read[2] == ["b", "a", "ɪ"] and read[3] == ["ð", "ə"]
    read = default().read(["Is", "as", "yeah", "doesn’t"], "en")
    assert read == [["ɪ", "z"], ["æ", "z"], ["j", "æ"], ["d", "ʌ", "z", "ə", "n", "t"]]
    with pytest.raises(ValueError):
        default().read(["hallo"], "de")


def test_every_listed_english_word_has_sounds_the_model_knows():
    from ciada.letters import _misread, letters

    for word, sounds in _misread().items():
        assert "".join(letters(word, True)) == word and all(units(s) for s in sounds.split()), word


# ---------------------------------------------------------------- the whole thing
def test_align_end_to_end_on_a_made_up_signal():
    rng = np.random.default_rng(0)
    wav = (0.01 * rng.standard_normal(32000)).astype(np.float32)  # two seconds of noise: no speech, but the plumbing runs
    a = ciada.align(wav, "hola mundo", "es")
    assert [w.text for w in a.words] == ["hola", "mundo"] and abs(a.duration - 2.0) < 1e-6
    t = [x for w in a.words for s in w.sounds for x in (s.start, s.end)]
    assert t == sorted(t) and 0 <= t[0] and t[-1] <= 2.0 + 1e-6
    assert a.words[0].start_margin > 0 and a.to_dict()["words"][1]["text"] == "mundo"
    b = ciada.align(wav, sounds=[["o", "l", "a"], ["m", "u", "n", "d", "o"]])
    assert [(w.start, w.end) for w in b.words] == [(w.start, w.end) for w in a.words]


def test_live_end_to_end_on_a_made_up_signal():
    rng = np.random.default_rng(0)
    wav = (0.01 * rng.standard_normal(48000)).astype(np.float32)
    live = ciada.Live("hola mundo", "es")
    got = []
    for a in range(0, len(wav), 1600):
        got += live.feed(wav[a : a + 1600])
    got += live.finish()
    assert [w.text for w in got] == ["hola", "mundo"] and got == live.words and live.position == 2
    t = [x for w in got if w.said for s in w.sounds for x in (s.start, s.end)]
    assert t == sorted(t) and (not t or (0 <= t[0] and t[-1] <= 3.0 + 1e-6)) and abs(live.duration - 3.0) < 1e-6
    assert live.finish() == []
    with pytest.raises(ValueError):
        live.feed(wav[:1600])


def test_align_many_keeps_the_order_and_hands_back_failures():
    rng = np.random.default_rng(0)
    wav = (0.01 * rng.standard_normal(32000)).astype(np.float32)
    out = ciada.align_many([(wav, "hola mundo"), (wav[:100], "hola"), (wav, "bonjour le monde", "fr")], "es", workers=1)
    assert [w.text for w in out[0].words] == ["hola", "mundo"] and isinstance(out[1], ValueError)
    assert [w.text for w in out[2].words] == ["bonjour", "le", "monde"]
    assert ciada.align_many([]) == []


def test_no_piece_is_longer_than_the_cap_even_when_nothing_matches():
    rng = np.random.default_rng(5)
    said = _words(rng, 1500)
    text = _words(np.random.default_rng(6), 1500)  # a text that has nothing to do with the audio
    ev = long.Evidence(_rows([u for w in said for u in w]), text)
    ev.said[:] = True  # whatever the line-up thought, ask for every word
    cut = long.pieces(ev)
    assert all(b - a <= long.MAX_ROWS or (b - a) * sum(len(text[w]) for w in ws) <= long.MAX_ROWS * long.MOST_AT_ONCE for a, b, ws in cut)
    assert [w for _, _, ws in cut for w in ws] == list(range(1500))
    assert cut[0][0] == 0 and all(x[1] == y[0] for x, y in zip(cut, cut[1:]))


@pytest.mark.parametrize("sound", ["silence", "speech"])
@pytest.mark.parametrize("seconds", [70, 200, 600])
@pytest.mark.parametrize("where", ["front", "middle", "end"])
def test_no_word_is_looked_for_in_a_long_gap(where, seconds, sound):
    rng = np.random.default_rng(7)
    text, other = _words(rng, 60), _words(np.random.default_rng(8), 3000)
    k = {"front": 0, "middle": 30, "end": 60}[where]
    a, b = (_rows([u for w in part for u in w]) if part else np.zeros((0, _rows([1]).shape[1])) for part in (text[:k], text[k:]))
    gap = _rows([u for w in other for u in w])[: seconds * 50] if sound == "speech" else np.repeat(_rows([1])[-1:] * 0, seconds * 50, 0)
    if sound == "silence":
        gap[:, 0] = 1.0
    assert len(gap) == seconds * 50
    ev = long.Evidence(np.concatenate([a, gap, b]), text)
    cut = long.pieces(ev)
    assert [w for _, _, ws in cut for w in ws] == list(range(60))
    for f0, f1, ws in cut:  # a word's piece reaches the place where it was said
        for w in ws:
            assert f0 <= (len(a) if w < k else len(a) + len(gap) + len(b)) and f1 >= (0 if w < k else len(a) + len(gap))
            assert f1 - f0 <= long.MAX_ROWS or (f0 <= len(a) if w < k else f1 >= len(a) + len(gap))


def test_punctuation_items_of_a_list_take_no_time():
    from ciada.aligner import Alignment, Extra, Word, _only_marks, _with_marks

    words = ["so", ",", "50", "%", "...", "you", "!"]
    assert _only_marks(words, "en") == [1, 4, 6]
    found = Alignment([Word(w, k, k + 1) for k, w in enumerate(["so", "50", "%", "you"])], [], 5.0, extra=[Extra(3.9, 4.0, 3, ["ʌ"]), Extra(4.5, 5.0, 4, ["m"])])
    out = _with_marks(found, words, [1, 4, 6])
    assert [w.text for w in out.words] == words and [w.said for w in out.words] == [True, False, True, True, False, True, False]
    assert out.words[1].start is None and [x.before for x in out.extra] == [5, 7]


def test_textgrid_covers_the_whole_recording():
    from ciada.aligner import Alignment, Sound, Word

    a = Alignment(
        [Word('say "hi"', 0.5, 0.9, sounds=[Sound("h", 0.5, 0.6), Sound("a", 0.6, 0.9)]), Word("gone", None, None, said=False),
         Word("you", 1.2, 1.5, sounds=[Sound("j", 1.2, 1.3), Sound("u", 1.3, 1.5)])],
        [], 2.0,
    )  # fmt: skip
    grid = a.to_textgrid()
    assert 'name = "words"' in grid and 'name = "sounds"' in grid and 'text = "say ""hi"""' in grid and "gone" not in grid
    words = grid.split('name = "sounds"')[0]
    assert "intervals: size = 5" in words  # pause, word, pause, word, pause
    times = [float(x.split("=")[1]) for x in words.splitlines() if "xmin" in x or "xmax" in x][4:]
    assert times[0] == 0 and times[-1] == 2.0 and all(times[i] == times[i + 1] for i in range(1, len(times) - 1, 2))


def test_table_readers_read_what_their_spelling_says():
    from ciada.text import simple

    cases = {
        ("de", "Zeitung"): "tsaɪtuŋ", ("it", "famiglia"): "famiʎa", ("pt", "noite"): "noitʃi", ("pl", "cześć"): "tʃɛɕtɕ", ("tr", "çocuk"): "tʃodʒuk",
        ("sw", "ng'ombe"): "ŋombe", ("uk", "їжа"): "jiʒa", ("ka", "გამარჯობა"): "gamardʒɔba", ("hi", "भारत"): "bʱaːrət", ("am", "ሰላም"): "səlam",
    }  # fmt: skip
    for (language, word), sounds in cases.items():
        assert "".join(simple.read(word, language)) == sounds, (language, word)
    assert simple.read("নাগরিক", "bn") == ["n", "a", "g", "ɔ", "r", "i", "k"]  # Bengali keeps the vowel inside the word; Hindi drops it
    assert simple.read("लड़का", "hi") == ["l", "ə", "ɽ", "k", "aː"]
    assert simple.read("দ্বিতীয়", "bn")[-1] == "j"  # the dotted ya is j, whichever way it is encoded
    assert simple.read("ປະເທດລາວ", "lo") == ["p", "a", "tʰ", "e", "d", "l", "a", "w"]  # the vowel written before its consonant is read after it
    assert ciada.aligner.spell(["ປະເທດ", "Haiti", "ii"], "lo")[1:] == [["h", "a", "i", "t", "i"], None]  # a Latin name is read, a spelled-out run is left to the audio
    assert simple.read("မြန်မာ", "my") == ["m", "j", "a", "n", "m", "a"]
    assert simple.read("ကောင်း", "my") == ["k", "a", "u", "n"]  # the closing consonant is not said; it changes the vowel
    assert simple.read("လက်", "my") == ["l", "ɛ"]
    assert simple.read("កម្ពុជា", "km") == ["k", "ɑ", "m", "p", "u", "c", "i", "ə"]  # the second-series consonant gives ា its other value
    assert simple.read("ស្រុក", "km") == ["s", "r", "o", "k"]
    assert simple.read("hvid", "da") == ["v", "i", "ð"]
    assert simple.read("bhfuil", "ga") == ["w", "i", "l"]
    assert ciada.aligner.split("مان سنڌ ۾ رهندو", "sd")[2] == "۾"  # a Sindhi word written as one sign is kept
    assert ciada.aligner.spell(["iphoneду"], "ky") == [["i", "p", "o", "n", "e", "d", "u"]]  # a Latin name with an ending in the language's script
    assert ciada.aligner.spell(["internet"], "vi") == [["i", "n", "t", "e", "r", "n", "e", "t"]]  # hand-written readers fall back the same way
    assert simple.read("qoʻngʻiroq", "uz") == ["q", "o", "n", "ɣ", "i", "r", "ɒ", "q"]
    assert simple.read("中文", "de") is None  # letters of another script: not this reader's word
    assert len(simple.LANGUAGES) == len(set(simple.LANGUAGES)) >= 70


def test_every_table_reads_its_own_vowels_and_parses():
    from ciada.text import simple

    for code in simple.LANGUAGES:
        if code in simple._TABLES:
            vowels = simple._TABLES[code][0]
            assert simple.read(vowels[0] + vowels[-1], code), code


def test_any_language_reader_takes_letters_at_their_commonest_value():
    from ciada.text import simple

    assert simple.read_any("shanyu") == ["ʃ", "a", "ɲ", "u"]
    assert simple.read_any("ɲɔ́ɔ") == ["ɲ", "ɔ"]  # phonetic letters mean themselves, tone marks are dropped, a long vowel is one sound
    assert simple.read_any("123") is None


def test_an_unknown_language_code_falls_back_and_a_bad_one_is_refused():
    lp = np.zeros((40, 127), np.float32)
    assert ciada.aligner.read(["mata", "sepla"], "xx", lp) == [["m", "a", "t", "a"], ["s", "e", "p", "l", "a"]]
    with pytest.raises(ValueError, match="not a language code"):
        ciada.aligner.read(["mata"], "klingon-1", lp)
    assert {"de", "hi", "sw", "es", "en"} <= set(ciada.languages())


def test_models_give_finite_numbers_whatever_the_loudness():
    rng = np.random.default_rng(0)
    t = np.arange(32000) / 16000
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 30)) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    for wav in (np.zeros(32000), voice * 0.3, voice * 1e-4, voice * 30, rng.normal(size=32000), np.sign(voice)):
        wav = wav.astype(np.float32)
        lp, layers = speech.default()(wav)
        heard = network.default().listen(speech.mel(wav), layers, lp)
        assert np.isfinite(lp).all() and np.isfinite(heard.pause).all() and all(np.isfinite(b).all() for b in heard.layers)


def test_features_of_very_short_audio():
    for n in (1, 79, 80, 200, 401):
        assert speech.fbank(np.ones(n, np.float32)).shape[0] >= speech.MIN_FBANK_FRAMES
        assert np.isfinite(speech.raw_mel(np.ones(n, np.float32))).all()


def _unguarded(model):
    """Activations log(k + e^x) in the graph whose e^x can overflow (speech reaches x = 126, float32 stops at 88)."""
    made = {o: n for n in model.graph.node for o in n.output}
    fixed = {t.name: t for t in model.graph.initializer}
    bad = []
    for log in (n for n in model.graph.node if n.op_type == "Log"):
        add = made.get(log.input[0])
        for exp in (made[i] for i in (add.input if add is not None else ()) if i in made and made[i].op_type == "Exp"):
            top = made.get(exp.input[0])
            above = {"Min": slice(None), "Clip": slice(2, 3)}.get(top.op_type, slice(0)) if top is not None else slice(0)  # Clip's third input is its upper limit
            limits = [fixed[i] for i in top.input[above] if i in fixed] if top is not None else []
            if top is not None and top.op_type == "Neg" and made[top.input[0]].op_type == "Abs":
                continue  # e^-|x| cannot
            if not any(np.frombuffer(t.raw_data, np.float32).max() < 88 for t in limits):
                bad.append(log.name or log.output[0])
    return bad


def test_speech_model_cannot_overflow():
    onnx = pytest.importorskip("onnx")
    from ciada import models

    model = onnx.load(models.path("speech"))
    assert _unguarded(model) == []
    guards = sum(n.op_type == "Clip" and n.input[2:] == ["act_top"] for n in model.graph.node)
    for t in model.graph.initializer:
        if t.name == "act_top":
            t.raw_data = np.float32(1e9).tobytes()
    assert len(_unguarded(model)) == guards >= 24


def test_no_layer_has_a_width_that_onnxruntime_gets_wrong():
    """onnxruntime 1.22 to 1.24 work out an 8-bit product of 31, 63, 95, 127... columns wrong on Intel servers with AMX."""
    onnx = pytest.importorskip("onnx")
    from ciada import models

    for name in ("speech", "listen"):
        g = onnx.load(models.path(name)).graph
        shapes = {t.name: tuple(t.dims) for t in g.initializer}
        widths = [shapes[n.input[1]][-1] for n in g.node if n.op_type == "MatMulInteger"]
        assert len(widths) > 50 and all(w % 32 != 31 for w in widths)


def test_quiet_audio_is_raised_and_loud_audio_left_alone():
    voice = np.random.default_rng(0).normal(size=32000).astype(np.float32) * 0.1  # -20 dBFS
    assert raise_by(voice * 10) == 1.0
    for down in (1.0, 1e-1, 1e-3):
        assert abs(20 * np.log10(0.1 * down * raise_by(voice * down)) + 18) < 1
    mostly_silent = np.concatenate([np.zeros(16000 * 40, np.float32), voice])  # 5 % speech
    assert raise_by(mostly_silent) < 10
    assert np.isfinite(raise_by(np.zeros(32000, np.float32))) and raise_by(voice[:10]) == 1.0


def test_times_do_not_depend_on_how_loud_the_recording_is():
    t = np.arange(48000) / 16000
    voice = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 30)) * (np.sin(2 * np.pi * 1.5 * t) > 0) * 0.1
    voice = (voice + np.random.default_rng(0).normal(size=len(t)) * 1e-3).astype(np.float32)
    given = {"sounds": [["a", "m", "a"], ["s", "a"]]}
    a, b = (ciada.align(voice * g, **given) for g in (1.0, 1e-3))
    assert max(abs(x.start - y.start) + abs(x.end - y.end) for x, y in zip(a.words, b.words)) < 0.002


def test_leveling_ignores_silence_and_brings_a_quiet_speaker_closer():
    rng = np.random.default_rng(0)
    talk = rng.normal(size=(4000, 40)).astype(np.float32) * 2
    on = np.ones(4000, bool)
    assert np.allclose(speech.level(talk.copy(), on=on), speech.level(talk.copy()), atol=1e-5)  # nothing to correct
    quiet = talk.copy()
    quiet[2000:] -= 6
    apart = speech.level(quiet.copy(), on=on)
    was = speech.level(quiet.copy())
    gap = lambda x: x[:1000].mean() - x[-1000:].mean()
    assert gap(apart) < 0.4 * gap(was)
    still = np.full((30000, 40), -15, np.float32) + rng.normal(size=(30000, 40)).astype(np.float32) * 0.1
    long = np.concatenate([still, talk])
    on = speech.active(long)
    assert not on[:29000].any() and on[30000:].all()
    assert np.allclose(speech.level(long.copy(), on=on)[30000:], speech.level(talk.copy()), atol=0.15)


def test_tightened_moves_edges_beside_pauses_and_at_the_ends_of_the_file():
    from ciada import aligner

    W, S = aligner.Word, aligner.Sound
    words = [W("a", 0.06, 0.30, sounds=[S("a", 0.06, 0.30)]), W("b", 0.30, 0.50, sounds=[S("b", 0.30, 0.40), S("i", 0.40, 0.50)]),
             W("x", None, None, said=False), W("c", 0.80, 0.812, sounds=[S("s", 0.80, 0.812)]), W("d", 1.0, 1.5, sounds=[S("d", 1.0, 1.5)])]  # fmt: skip
    before = aligner.Alignment(words, [], 2.0)
    after = before.tightened()
    assert [(w.start, w.end) for w in after.words] == [(0.0, 0.30), (0.30, 0.49), (None, None), (0.804, 0.808), (1.01, 1.49)]
    assert after.words[1].sounds[-1].end == 0.49 and before.words[0].start == 0.06
    assert aligner.Alignment(words, [], 1.55).tightened().words[-1].end == 1.55
    same = before.tightened(file_edge=0, pause=0)
    assert [(w.start, w.end) for w in same.words] == [(w.start, w.end) for w in words]
    closed = before.tightened(file_edge=0, start=0, closure=0.025)  # only a stop after a pause starts earlier
    assert [w.start for w in closed.words] == [0.06, 0.30, None, 0.80, 0.975] and closed.words[4].sounds[0].start == 0.975
    near = aligner.Alignment([W("a", 0.0, 0.5, sounds=[S("a", 0.0, 0.5)]), W("d", 0.52, 0.9, sounds=[S("d", 0.52, 0.9)])], [], 2.0)
    assert near.tightened(start=0, pause=0, closure=0.1).words[1].start == 0.5  # never into the word before


def test_tightened_stays_out_of_speech_that_the_text_does_not_have():
    from ciada import aligner

    W, S = aligner.Word, aligner.Sound
    words = [W("a", 0.05, 0.3, sounds=[S("a", 0.05, 0.3)]), W("d", 1.0, 1.5, sounds=[S("d", 1.0, 1.5)])]
    closed = aligner.Alignment(words, [], 2.0, extra=[aligner.Extra(0.4, 0.98, 1, ["m"])]).tightened(start=0, pause=0, closure=0.025)
    assert closed.words[1].start == 0.98
    assert aligner.Alignment(words, [(0.4, 0.98)], 2.0).tightened(start=0, pause=0, closure=0.1).words[1].start == 0.98


def test_an_edge_of_hardly_any_weight_still_has_a_place():
    from ciada import search

    q = np.full(9, 2e-10)  # as before a long pause: over `least`, but no 21 steps of it are
    x, *_ = search._place([[(1000, np.concatenate([q, np.zeros(200), q]))]], np.zeros(1), least=1e-9)
    assert 1000 <= x[0] <= 1220


def test_an_edge_goes_where_most_weight_lies_within_40_ms_and_sure_counts_20():
    from ciada import search

    q = np.zeros(60)
    q[10:13] = 0.15  # one narrow heap
    q[30], q[37], q[44] = 0.2, 0.15, 0.2  # a wide one that holds more
    x, sure, _, whole = search._place([[(100, q)]], np.zeros(1))
    assert abs(x[0] - 137) < 1e-9 and abs(sure[0] - 0.15) < 1e-9 and abs(whole[0] - 1) < 1e-9
    x, sure, _, whole = search._place([[(500, np.zeros(9))], [(100, q)]], np.array([7.0, 0.0]), least=1e-9)  # an edge nothing leads to, as in live use
    assert x[0] == 7 and sure[0] == 1 and whole[0] == 0 and abs(x[1] - 137) < 1e-9


def test_models_can_be_loaded_by_several_threads_at_once(monkeypatch):
    """The memory they share is set up once. Setting it up again while another thread loads a model crashed the program."""
    import threading

    from ciada import models

    made = []
    monkeypatch.setattr(models, "_pooled", False)
    monkeypatch.setattr(models, "_make_pool", made.append)
    start, loaded = threading.Barrier(4), []

    def load():
        start.wait()
        loaded.append(models._share_memory("onnxruntime"))

    threads = [threading.Thread(target=load) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loaded) == 4 and made == ["onnxruntime"]
