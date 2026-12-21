"""Alignment while the audio is still arriving.

    live = ciada.Live("el gato duerme en la cama", "es")
    for chunk in microphone:              # 16 kHz samples, any chunk size
        for word in live.feed(chunk):     # words that are now final
            print(word.text, word.start, word.end)
    rest = live.finish()                  # what was said after the last feed; unread words have said=False

Each pass looks at the audio since the last final word and asks how far into the remaining text
the speaker has got, with the end left open (`search.decode_open`). A word becomes final once the
model places its end at least `delay` seconds before the newest audio: the last few hundred
milliseconds have no right-hand context yet, and edges there still move.

The text is read up front, so every word must be readable from its spelling (or pass `sounds=`).
Arabic and Urdu are aligned without the short vowels their script leaves out, which `align` adds
by ear; expect them to be less exact here.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from . import letters, network, search, speech
from .aligner import Sound, Word, _flat, bare, split
from .audio import SAMPLE_RATE, load_audio
from .long import heard as heard_sounds
from .sounds import units
from .text import LANGUAGES as RULE_LANGUAGES
from .text import sounds_for
from .text.choose import ctc_log_prob

CONTEXT = 2.0  # seconds of audio before the open stretch that the speech model also hears
SOUNDS_PER_SECOND = 30  # no one speaks faster: bounds the text one pass is given
IDLE = 20.0  # seconds without a final word before the open stretch is cut back
KEPT = 8.0  # ... to this many seconds
HEARD_SHARE, MARGIN = 0.34, 0.04  # share of a word's sounds that must have been heard in its span, give or take 40 ms
FIT = -8.0  # worst fit, per sound, of a word's sounds to the quick read of its stretch
_ROW = int(speech.FRAME * SAMPLE_RATE)  # samples per row of the speech model
_STEP = int(speech.STEP * SAMPLE_RATE)  # samples per mel step
_LEVEL_STEPS = int(30.0 / speech.STEP)  # loudness is judged over the last 30 s


def _read(words: Sequence[str], language: str) -> list[list[str]]:
    code = language if language in RULE_LANGUAGES else language.split("-")[0].lower()
    clean = [bare(w) for w in words]
    if code in RULE_LANGUAGES:
        sounds = sounds_for(clean, language)
    elif code in letters.LANGUAGES():
        sounds = letters.default().read(clean, code)
    else:
        raise ValueError(f"cannot read text in {language!r}; pass the sounds of each word as sounds=")
    unread = [w for w, s in zip(words, sounds) if not s]
    if unread:
        raise ValueError(f"cannot read {unread[0]!r} as {language!r}: live alignment needs every word readable, or sounds=")
    return [list(s) for s in sounds]


class Live:
    """Aligns a known text to audio as it arrives.

    text, language, sounds: as for `ciada.align`.
    delay: seconds a word's end must lie behind the newest audio before the word is final.
        Shorter is sooner and a little less exact.
    every: seconds of new audio between passes.

    words: the final words so far. position: the index of the first word that is not final yet.
    """

    def __init__(self, text=None, language: str | None = None, *, sounds=None, delay: float = 0.5, every: float = 0.25):
        words = list(split(text, language) if isinstance(text, str) else text or [])
        if sounds is not None:
            self._sounds = [list(w) for w in sounds]
            if not words:
                words = ["".join(w) for w in self._sounds]
            if len(words) != len(self._sounds) or not all(self._sounds):
                raise ValueError("sounds must hold one non-empty list of IPA strings per word of the text")
        elif not words:
            raise ValueError("no words to align: text is empty")
        elif language is None:
            raise ValueError("give language= or the sounds of each word as sounds=")
        else:
            self._sounds = _read(words, language)
        self._text = words
        self.delay, self.every = float(delay), float(every)
        self.words: list[Word] = []
        self._audio = np.zeros(0, np.float32)  # from sample self._first on
        self._first = 0  # index, in the whole stream, of self._audio[0]
        self._total = 0  # samples fed so far
        self._open = 0.0  # seconds: where the stretch still being searched begins
        self._floor = 0.0  # seconds: end of the last final word
        self._lead = False  # whether the stretch begins with the last final word
        self._last_pass = 0
        self._done = False
        self._mel = np.zeros((0, speech.MEL_BANDS), np.float32)  # unlevelled mel of recent audio, from step self._mel_at on
        self._mel_at = 0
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
        wav = load_audio(samples, sample_rate)
        self._audio = np.concatenate([self._audio, wav])
        self._total += len(wav)
        if self.position >= len(self._text) or self._total - self._last_pass < self.every * SAMPLE_RATE:
            return []
        return self._pass(self.delay)

    def finish(self) -> list[Word]:
        """No more audio: settles what is left. Words that were never reached come back with said=False."""
        if self._done:
            return []
        self._done = True
        out = self._pass(0.0) if self.position < len(self._text) else []
        rest = [Word(t, None, None, said=False) for t in self._text[self.position :]]
        self.words += rest
        return out + rest

    def _pass(self, delay: float) -> list[Word]:
        self._last_pass = self._total
        if self.duration - self._open > IDLE:  # nothing recognized for a long time: do not let the stretch grow
            self._open, self._lead = self.duration - KEPT, False
            self._floor = max(self._floor, self._open)
        # the speech model hears some audio before the open stretch; rows before the stretch are dropped
        begin = max(0, int((self._open - CONTEXT) * SAMPLE_RATE) // _ROW * _ROW)
        if begin > self._first:
            self._audio, self._first = self._audio[begin - self._first :], begin
        wav = self._audio
        if len(wav) < SAMPLE_RATE // 4:
            return []
        if self._speech is None:
            self._speech, self._net = speech.default(), network.default()
        lp, layers = self._speech(wav)
        # levelled to all the audio of the last half minute, not just to this stretch
        mel = speech.raw_mel(wav)
        at = self._first // _STEP
        keep = max(0, at + len(mel) - _LEVEL_STEPS)
        old = self._mel[max(0, keep - self._mel_at) : max(0, at - self._mel_at)]
        self._mel = np.concatenate([old, mel[max(0, keep - at) :]]) if len(old) else mel[max(0, keep - at) :].copy()
        self._mel_at = max(keep, at - len(old))
        mel = speech.level(mel, self._mel)
        skip = min(int(round((self._open * SAMPLE_RATE - self._first) / _ROW)), max(len(lp) - 2, 0))
        skip = max(skip, 0)
        seconds = (len(lp) - skip) * speech.FRAME
        room = int(seconds * SOUNDS_PER_SECOND) + 15
        # the last final word is given again as a lead-in, so the edge after it is seen from both sides
        lead = 1 if self._lead else 0
        part, n = [], 0
        for w in self._sounds[self.position - lead :]:
            if part and n + len(w) > room:
                break
            part.append(w)
            n += len(w)
        flat, word = _flat(part)
        heard = self._net.listen(mel[4 * skip :], layers[skip:], lp[skip:])
        got = search.decode_open(self._net.pairs(heard, flat, word), word)
        if got is None:
            return []
        zero = self._first / SAMPLE_RATE + skip * speech.FRAME  # time of the stretch's first step
        newest = heard.steps * speech.STEP
        out, k, floor = [], len(part[0]) if lead else 0, self._floor
        if lead and not (got.ended[k - 1] > 0.5):
            return []
        quick = np.asarray(lp[skip:], np.float64)
        quick = quick - np.logaddexp.reduce(quick, axis=1, keepdims=True)
        top = quick.max(axis=1)
        voiced = np.array([h[1] for h in heard_sounds(quick)], float) * speech.FRAME + speech.FIRST_FRAME
        # Words the search has finished, and whether the speech model's own quick read backs each one:
        # in silence or noise before the speaker starts the search can still lay words down, so a word
        # needs sounds heard in its span (one for a short word, a third of them otherwise) that do not
        # rule its own sounds out. A word without that backing waits for a later word that has it.
        ripe, backed, at = [], 0, k
        for sounds in part[lead:]:
            j = at + len(sounds) - 1
            if not (got.ended[j] > 0.5 and got.started[at] > 0.5 and got.end[j] <= newest - delay):
                break
            ripe.append((at, j, sounds))
            ok = not delay  # once the audio is over nothing more will be learned
            if not ok:
                there = int(((voiced >= got.start[at] - MARGIN) & (voiced <= got.end[j] + MARGIN)).sum())
                ok = there >= (max(1, int(np.ceil(HEARD_SHARE * len(sounds)))) if len(sounds) > 3 else 1)
            if ok and delay:
                i0 = max(0, int((got.start[at] - speech.FIRST_FRAME) / speech.FRAME))
                i1 = max(min(len(quick), int(np.ceil((got.end[j] - speech.FIRST_FRAME) / speech.FRAME)) + 1), i0 + 1)
                ids = [u for x in sounds for u in units(x)]
                ok = i1 - i0 >= len(ids) and (ctc_log_prob(quick[i0:i1], ids) - top[i0:i1].sum()) / max(len(ids), 1) >= FIT
            if ok:
                backed = len(ripe)
            at = j + 1
        for k, j, sounds in ripe[:backed]:
            start = np.maximum.accumulate(np.maximum(got.start[k : j + 1] + zero, floor))
            end = np.maximum(np.maximum.accumulate(np.maximum(got.end[k : j + 1] + zero, floor)), start)
            start[1:] = np.maximum(start[1:], end[:-1])
            out.append(
                Word(
                    self._text[self.position + len(out)],
                    round(float(start[0]), 4),
                    round(float(end[-1]), 4),
                    sounds=[Sound(s, round(float(a), 4), round(float(b), 4)) for s, a, b in zip(sounds, start, end)],
                )
            )
            floor = float(end[-1])
        if out:
            self.words += out
            self._floor = floor
            self._open, self._lead = out[-1].start, True
        return out
