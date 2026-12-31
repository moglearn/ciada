"""Alignment while the audio is still arriving.

    live = ciada.Live("el gato duerme en la cama", "es")
    for chunk in microphone:              # 16 kHz samples (or say sample_rate=), any chunk size
        for word in live.feed(chunk):     # words that are now final
            print(word.text, word.start, word.end)
    rest = live.finish()                  # what was said after the last feed; unread words have said=False

Each pass looks at the audio since the last final word and asks how far into the remaining text
the speaker has got, with the end left open (`search.decode_open`). A word becomes final once the
model places its end at least `delay` seconds before the newest audio: the last few hundred
milliseconds have no right-hand context yet, and edges there still move. When the end could lie in
more than one place the word waits up to WAIT seconds longer. Speech that is not in the text (a false
start, a remark, talk after the last word) is passed over, see `follow`.

The text is read up front, so every word must be readable from its spelling (or pass `sounds=`).
Arabic, Urdu, Persian, Pashto, Sindhi and Hebrew are aligned without the short vowels their script
leaves out, which `align` adds by ear; expect them to be less exact here.
"""

from __future__ import annotations

import bisect
from typing import Sequence

import numpy as np

from . import network, search, speech
from .aligner import Sound, Word, _only_marks, given, spell, words_of
from .audio import SAMPLE_RATE, Stream, raise_by
from .codes import known
from .follow import ASIDE, FOUND, Followed, follow
from .long import heard as heard_sounds
from .sounds import unit_table, units
from .text.choose import ctc_log_prob

CONTEXT = 2.0  # seconds of audio before the open stretch that the speech model also hears
SOUNDS_PER_SECOND = 30  # no one speaks faster: bounds the text one pass is given
IDLE = 20.0  # seconds without a final word before the open stretch is cut back
KEPT = 8.0  # ... to this many seconds
ROOM = -55.0  # dBFS: how loud the quiet parts may become when a quiet voice is made louder
AT_MOST = 5 * SAMPLE_RATE  # samples one pass takes in at once
SURE = 0.5  # a word whose end is less sure than this ...
WAIT = 0.5  # ... is held back up to this many seconds longer
HEARD_SHARE, MARGIN = 0.34, 0.04  # share of a word's sounds that must have been heard in its span, give or take 40 ms
FIT = -7.0  # worst fit, per sound, of a word's sounds to the quick read of its stretch
SHARE = 0.4  # ... or this share of what a few sounds are worth when each of them is heard as written
DOUBT = 1.2  # a word waits while the sounds after it fit the text worse than this
SILENT = 1.0  # seconds without a sound after which a word waits no longer
SILENT_LONG = 3.0  # ... and after which speech about as long as the text is taken for it
FAINT = 0.15  # ... and may be worth as little as this for each sound heard (other speech: less in 98 of 100)
LIKE = -0.13  # ... and must be worth at least this for each sound with nothing passed over (a reading in loud noise: -0.06 and more, other speech: -0.18 and less, seven languages)
LONG = 60  # sounds without a final word after which none does: this voice is just hard to make out
AFTER = 0.3  # seconds of silence the models are given after the last sample: a sound at the very end is only heard with something behind it
BEGUN = 0.01  # ... which also finds places for sounds that were cut off. A word at the end was said if its last sound began this long before the audio stopped, and if nobody speaks faster than it
LEAD_IN = 1.0  # seconds before the first sound of the text that are searched too
_STEP = int(speech.STEP * SAMPLE_RATE)  # samples per mel step
_LEVEL_STEPS = int(30.0 / speech.STEP)  # loudness is judged over the last 30 s


def _read(words: Sequence[str], language: str) -> list[list[str]]:
    sounds = spell(words, language)
    unread = [w for w, s in zip(words, sounds) if not s]
    if unread:
        raise ValueError(f"cannot read {unread[0]!r} as {language!r}: live alignment needs every word readable, or sounds=")
    return [list(s) for s in sounds]


def raise_live(wav: np.ndarray) -> float:
    """What to multiply live audio by. As `raise_by`, but the quietest tenth stays under ROOM: before anyone
    has spoken there is only room noise, and made as loud as speech it is taken for speech."""
    n = SAMPLE_RATE // 40
    power = np.square(wav[: len(wav) // n * n].reshape(-1, n) - wav.mean(), dtype=np.float32).mean(1)
    quiet = 10 * np.log10(max(float(np.percentile(power, 10)), 1e-20)) if len(power) else ROOM
    return max(1.0, min(raise_by(wav), 10 ** ((ROOM - quiet) / 20)))


class _QuickRead:
    """What the speech model alone makes of a stretch: in silence or noise before the speaker starts the
    search can still lay words down, and this tells them from words that were said."""

    def __init__(self, log_probs: np.ndarray):
        lp = np.asarray(log_probs, np.float64)
        self.lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
        self.top = self.lp.max(axis=1)
        self.heard = heard_sounds(self.lp)
        self.voiced = np.array([h[1] for h in self.heard], float) * speech.FRAME + speech.FIRST_FRAME  # when each sound was heard

    def follow(self, words: Sequence[Sequence[str]], whole: bool, aside: float = ASIDE) -> Followed:
        return follow([h[0] for h in self.heard], [[u for s in w for u in units(s)] for w in words], unit_table(), whole, aside)

    def like(self, words: Sequence[Sequence[str]]) -> float:
        """What each sound is worth if all that was heard is to be these words."""
        n = sum(len(units(s)) for w in words for s in w)
        return sum(self.follow(words, True, aside=np.inf).worth) / max(len(self.heard), n, 1)

    def between(self, i: int) -> int:
        """A row between sound i - 1 and sound i of those heard."""
        if not 0 < i < len(self.heard):
            return 0 if i <= 0 else len(self.lp)
        return min(int((self.heard[i - 1][2] + self.heard[i][1]) / 2 + speech.FIRST_FRAME / speech.FRAME + 0.5), len(self.lp) - 1)

    def backs(self, sounds: Sequence[str], start: float, end: float) -> bool:
        """Whether sounds were heard in the word's span (one for a short word, a third of them otherwise) that do not rule its own sounds out."""
        there = int(((self.voiced >= start - MARGIN) & (self.voiced <= end + MARGIN)).sum())
        if there < (int(np.ceil(HEARD_SHARE * len(sounds))) if len(sounds) > 3 else 1):
            return False
        a = max(0, int((start - speech.FIRST_FRAME) / speech.FRAME))
        b = max(min(len(self.lp), int(np.ceil((end - speech.FIRST_FRAME) / speech.FRAME)) + 1), a + 1)
        ids = [u for s in sounds for u in units(s)]
        return b - a >= len(ids) and (ctc_log_prob(self.lp[a:b], ids) - self.top[a:b].sum()) / max(len(ids), 1) >= FIT


class Live:
    """Aligns a known text to audio as it arrives.

    text, language, sounds: as for `ciada.align`.
    delay: seconds a word's end must lie behind the newest audio before the word is final
        (up to half a second more when its end is unclear).
        Shorter is sooner and a little less exact.
    every: seconds of new audio between passes.

    words: the final words so far. position: the index of the first word that is not final yet.
    """

    def __init__(self, text=None, language: str | None = None, *, sounds=None, delay: float = 0.5, every: float = 0.25):
        language = known(language) if language is not None else None
        words = words_of(text, language)
        self._marks: dict[int, list[str]] = {}  # which word they stand before -> the marks
        if sounds is not None:
            words, self._sounds = given(sounds, words)
        elif not words:
            raise ValueError("no words to align: text is empty")
        elif language is None:
            raise ValueError("give language= or the sounds of each word as sounds=")
        else:
            marks = _only_marks(words, language)  # items of a list that are punctuation alone
            if len(marks) < len(words):
                for k in marks:
                    self._marks.setdefault(k - bisect.bisect_left(marks, k), []).append(words[k])
                words = [w for k, w in enumerate(words) if k not in set(marks)]
            self._sounds = _read(words, language)
        self._text = words  # without those marks
        self._at = 0  # which of them is next
        self.delay, self.every = float(delay), float(every)
        self.words: list[Word] = []
        self._stream = Stream()
        self._audio = np.zeros(0, np.float32)  # from sample self._first on
        self._first = 0  # index, in the whole stream, of self._audio[0]
        self._total = 0  # samples fed so far
        self._open = 0.0  # seconds: where the stretch still being searched begins
        self._floor = 0.0  # seconds: end of the last final word
        self._lead = False  # whether the stretch begins with the last final word
        self._last_pass = 0
        self._done = False
        self._mel = np.zeros((0, speech.MEL_BANDS), np.float32)  # unleveled mel of recent audio, from step self._mel_at on
        self._mel_at = 0
        self._again = False  # whether another search of the same audio may find more
        self._speech = self._net = None  # loaded by the first pass

    @property
    def position(self) -> int:
        return len(self.words)

    @property
    def duration(self) -> float:
        return self._total / SAMPLE_RATE

    def feed(self, samples, sample_rate: int | None = None) -> list[Word]:
        """Add audio; returns the words that became final."""
        if self._done:
            raise ValueError("finish() was already called")
        wav, again = self._stream.feed(samples, sample_rate)
        if again != 1.0:  # what was taken for samples between -1 and 1 were integers
            self._audio = self._audio * np.float32(again)
            self._mel = self._mel + 2 * np.float32(np.log(again))
        return self._take(wav)

    def _take(self, wav: np.ndarray) -> list[Word]:
        out: list[Word] = []
        for a in range(0, len(wav), AT_MOST):  # a long chunk is gone through bit by bit
            part = wav[a : a + AT_MOST]
            self._total += len(part)
            if self._at >= len(self._text):  # nothing left to find: keep no audio
                self._audio, self._first = self._audio[:0], self._total
                continue
            self._audio = np.concatenate([self._audio, part])
            # nothing new for a while: a pass over a long stretch costs more, so there are fewer of them
            open_ = self._total / SAMPLE_RATE - self._open
            if self._total - self._last_pass >= self.every * max(1.0, open_ / 6.0) * SAMPLE_RATE:
                out += self._pass(self.delay)
        return out

    def finish(self) -> list[Word]:
        """No more audio: settles what is left. Words that were never reached come back with said=False."""
        if self._done:
            return []
        out = self._take(self._stream.finish())
        self._done = True
        out += self._pass(0.0, last=True) if self._at < len(self._text) else []
        return out + self._final([Word(t, None, None, said=False) for t in self._text[self._at :]])

    def _final(self, words: list[Word]) -> list[Word]:
        """Adds the next words of the text to those that are final, with the marks that stand between them."""
        out: list[Word] = []
        for w in words:
            before = self._marks.pop(self._at, []) if not self._at else []
            self._at += 1
            out += [Word(m, None, None, said=False) for m in before] + [w] + [Word(m, None, None, said=False) for m in self._marks.pop(self._at, [])]
        self.words += out
        return out

    def _hear(self, last: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The speech model's output, its layers and the leveled mel bands of the audio kept, or None while there is too little.
        last: the audio is over, and silence is heard after it."""
        if self.duration - self._open > IDLE:  # nothing recognized for a long time: do not let the stretch grow
            self._open, self._lead = self.duration - KEPT, False
            self._floor = max(self._floor, self._open)
        # the speech model hears some audio before the open stretch; rows before the stretch are dropped
        begin = max(0, int((self._open - CONTEXT) * SAMPLE_RATE) // speech.ROW_SAMPLES * speech.ROW_SAMPLES)
        if begin > self._first:
            self._audio, self._first = self._audio[begin - self._first :], begin
        wav = self._audio
        if len(wav) < SAMPLE_RATE // (20 if last else 4):
            return None
        if self._speech is None:
            self._speech, self._net = speech.default(), network.default()
        gain = np.float32(raise_live(wav))
        if last:
            wav = np.concatenate([wav, np.zeros(int(AFTER * SAMPLE_RATE), np.float32)])
        lp, layers = self._speech(wav * gain)
        # leveled to all the audio of the last half minute, not just to this stretch
        mel = speech.raw_mel(wav * gain) - 2 * np.log(gain)  # the gain changes as audio comes in, so the kept bands are without it
        at = self._first // _STEP
        keep = max(0, at + len(mel) - _LEVEL_STEPS)
        old = self._mel[max(0, keep - self._mel_at) : max(0, at - self._mel_at)]
        self._mel = np.concatenate([old, mel[max(0, keep - at) :]]) if len(old) else mel[max(0, keep - at) :].copy()
        self._mel_at = max(keep, at - len(old))
        return lp, layers, speech.level(mel, self._mel)

    def _pass(self, delay: float, last: bool = False) -> list[Word]:
        """Search the open stretch; returns the words that became final. last: the audio is over."""
        out = []
        self._again = True
        while self._again and self._at < len(self._text):  # beyond speech that is not in the text there may be more words
            self._again = False
            out += self._search(delay, last)
        return out

    def _go_on_from(self, row: int) -> None:
        """What was heard before this row of the audio kept is not in the text: the next search begins there."""
        begin = self._first / SAMPLE_RATE + row * speech.FRAME
        self._again = begin > self._open + speech.FRAME
        if self._again:
            self._open, self._lead = begin, False

    def _search(self, delay: float, last: bool) -> list[Word]:
        self._last_pass = self._total
        got = self._hear(last)
        if got is None:
            return []
        lp, layers, mel = got
        skip = max(0, min(round((self._open * SAMPLE_RATE - self._first) / speech.ROW_SAMPLES), len(lp) - 2))
        seconds = (len(lp) - skip) * speech.FRAME
        room = int(seconds * SOUNDS_PER_SECOND) + 15
        # the last final word is given again as a lead-in, so the edge after it is seen from both sides
        lead = 1 if self._lead else 0
        part, n = [], 0
        for w in self._sounds[self._at - lead :]:
            if part and n + len(w) > room:
                break
            part.append(w)
            n += len(w)
        quick = _QuickRead(lp[skip:])
        enough = lambda words: min(FOUND, SHARE * sum(map(len, words)))  # what words must be worth to be taken for the text
        newest = (len(mel) - speech.ROW_STEPS * skip) * speech.STEP
        quiet = newest - quick.voiced[-1] if len(quick.voiced) else np.inf  # seconds since the last sound
        silent = quiet > SILENT
        # as much was said as is left of the text, and then nothing: that was the text, however it was heard
        whole = self._at - lead + len(part) == len(self._sounds)
        all_ = whole and (last or quiet > (SILENT if lead else SILENT_LONG)) and 0.5 * n <= len(quick.heard) <= 2 * n + 3 and (lead or not self._at)
        all_ = all_ and quick.like(part) >= LIKE
        said = quick.follow(part, whole)
        if last and not lead and max(said.word, default=-1) < 0 and not all_:  # nothing that was heard is in the text
            return []

        def is_text(worth: float) -> bool:
            """Whether what was matched to the words left is the text. At the end, or once it has been silent for a while, nothing
            more will be learned, and a fair share of what was heard is enough."""
            return worth >= enough(self._sounds[self._at :]) or (last or silent) and worth > FAINT * len(quick.heard)

        if not lead:  # in a long silence or noise before the first word the search finds places for it
            begins = next((v for v, w in zip(quick.voiced, said.word) if w >= 0), 0.0)
            if begins > 2 * LEAD_IN:
                if is_text(sum(said.worth)) or all_:
                    self._go_on_from(skip + int((float(begins) - LEAD_IN) / speech.FRAME))
                return []
        stop, over = len(lp), False  # over: other speech follows, so what comes before it is complete
        asides = said.asides
        if all_ and asides and not is_text(sum(said.worth[asides[0][2] :])):  # the text, only badly heard
            if not last:  # with more audio it may show that it was not
                return []
            asides = []
        if asides:
            first, end, w = asides[0]
            if w <= lead:  # speech that is not in the text, before the next word of it
                if is_text(sum(said.worth[w:])):
                    self._go_on_from(skip + quick.between(end))
                return []  # and nothing of the text after it yet, or not surely
            before, after = sum(said.worth[lead:w]), is_text(sum(said.worth[w:])) or all_
            if after and before < 0:  # the words before that speech were not said there: they stand at its end, with what follows
                self._go_on_from(skip + quick.between(max(end - 2 * sum(map(len, part[lead:w])), first)))
                return []
            # The reader was reading and these were all that was left: then they were said, however they were heard.
            rest = lead and self._at - lead + w == len(self._sounds)
            if not (after or rest) and before < enough(part[lead:w] if lead or last else self._sounds[self._at :]):
                return []  # a few sounds of other speech always resemble a word
            part, stop, over = part[:w], max(skip + quick.between(first), skip + 2), True
        # words that the reader has passed over have no place in the audio; the search would find them one in the words after them
        passed = {i for a, b in said.skipped if b <= len(part) and sum(said.worth[b:]) >= FOUND for i in range(max(a, lead), b)}
        kept = [i for i in range(len(part)) if i not in passed]
        worth, over_part = [said.worth[i] for i in kept], sum(said.worth[len(part) :])
        part = [part[i] for i in kept]
        if over and len(part) == lead:  # none of the words before that speech was read
            self._go_on_from(skip + quick.between(end))
            return self._final([Word(t, None, None, said=False) for t in self._text[self._at : self._at + len(passed)]])
        flat, word = search.flat(part)
        heard = self._net.listen(mel[speech.ROW_STEPS * skip : speech.ROW_STEPS * stop], layers[skip:stop], lp[skip:stop])
        scores = self._net.pairs(heard, flat, word)
        closed = search.decode(scores, word) if over else None
        got = search.Partial(closed.start, closed.end, *[np.ones(len(flat))] * 3) if closed else search.decode_open(scores, word)
        if got is None:
            return []
        zero = self._first / SAMPLE_RATE + skip * speech.FRAME  # time of the stretch's first step
        over_at = self.duration - zero if last else np.inf  # where the audio stops
        out, k, floor = [], len(part[0]) if lead else 0, self._floor
        if lead and not (got.ended[k - 1] > 0.5):
            return []
        # Words the search has finished, and whether the quick read backs each one.
        # A word without that backing waits for a later word that has it.
        unsure = not (last or over or len(quick.heard) > LONG)  # there may be other speech that is still too short to tell
        ripe, backed, at = [], 0, k
        for i, sounds in enumerate(part[lead:], lead):
            j = at + len(sounds) - 1
            if not (got.ended[j] > 0.5 and got.started[at] > 0.5 and got.end[j] <= newest - delay):
                break
            if not last and got.sure[j] < SURE and got.end[j] > newest - delay - WAIT:
                break
            if got.end[j] > over_at - MARGIN and (got.start[j] > over_at - BEGUN or min(got.end[j], over_at) - got.start[at] < len(sounds) / SOUNDS_PER_SECOND):
                break  # cut off by the end of the audio
            ripe.append((at, j, sounds))
            fits = last or over or quick.backs(sounds, got.start[at], got.end[j])  # once the audio is over nothing more will be learned
            if fits and unsure:
                so_far, rest = sum(worth[lead + backed : i + 1]), sum(worth[i + 1 :]) + over_part
                begun = lead or all_ or is_text(so_far + rest)
                fits = so_far > 0 and rest > -DOUBT and begun or all_
            if fits:
                backed = len(ripe)
            at = j + 1
        self._again = over and backed > 0
        at = self._at - lead  # of the first word of the part
        for i, (k, j, sounds) in zip(kept[lead:], ripe[:backed]):
            out += [Word(t, None, None, said=False) for t in self._text[self._at + len(out) : at + i]]
            start = np.maximum.accumulate(np.maximum(got.start[k : j + 1] + zero, floor))
            end = np.maximum(np.maximum.accumulate(np.maximum(np.minimum(got.end[k : j + 1], over_at) + zero, floor)), start)
            start[1:] = np.maximum(start[1:], end[:-1])
            out.append(
                Word(
                    self._text[at + i],
                    round(float(start[0]), 4),
                    round(float(end[-1]), 4),
                    sounds=[Sound(s, round(float(a), 4), round(float(b), 4)) for s, a, b in zip(sounds, start, end)],
                )
            )
            floor = float(end[-1])
        if out:
            self._floor = floor
            self._open, self._lead = out[-1].start, True
        return self._final(out)
