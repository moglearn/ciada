<p align="center">
  <a href="https://ciada.dev/">
    <picture>
      <source media="(max-width: 610px)" srcset="docs/assets/cover-even-compact.svg">
      <img src="docs/assets/cover-even.svg" width="100%" alt="Ciada. Pretty good forced alignment. #1 on FA-Bench, Dec 31, 2026. 1,000+ languages. 0 dictionaries needed. 37% fewer errors than MFA. 15 MB for all languages.">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://pypi.org/project/ciada/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/pypi/v/ciada?label=PyPI&amp;style=flat-square&amp;labelColor=161b22&amp;color=2d343d"><img src="https://img.shields.io/pypi/v/ciada?label=PyPI&amp;style=flat-square&amp;labelColor=f2efe4&amp;color=e6e2d3" alt="Latest version on PyPI"></picture></a>
  <a href="https://pypi.org/project/ciada/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/Python-3.10%2B-2d343d?style=flat-square&amp;labelColor=161b22"><img src="https://img.shields.io/badge/Python-3.10%2B-e6e2d3?style=flat-square&amp;labelColor=f2efe4" alt="Python 3.10 or newer"></picture></a>
  <a href="https://github.com/moglearn/ciada/actions/workflows/ci.yml"><picture><source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/github/actions/workflow/status/moglearn/ciada/ci.yml?branch=main&amp;label=tests&amp;style=flat-square&amp;labelColor=161b22&amp;color=2d343d"><img src="https://img.shields.io/github/actions/workflow/status/moglearn/ciada/ci.yml?branch=main&amp;label=tests&amp;style=flat-square&amp;labelColor=f2efe4&amp;color=e6e2d3" alt="Test status"></picture></a>
  <a href="https://pepy.tech/projects/ciada"><picture><source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/pepy/dt/ciada?label=downloads&amp;style=flat-square&amp;labelColor=161b22&amp;color=2d343d"><img src="https://img.shields.io/pepy/dt/ciada?label=downloads&amp;style=flat-square&amp;labelColor=f2efe4&amp;color=e6e2d3" alt="Total downloads from PyPI"></picture></a>
  <a href="LICENSE"><picture><source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/pypi/l/ciada?label=license&amp;style=flat-square&amp;labelColor=161b22&amp;color=2d343d"><img src="https://img.shields.io/pypi/l/ciada?label=license&amp;style=flat-square&amp;labelColor=f2efe4&amp;color=e6e2d3" alt="Apache-2.0 license"></picture></a>
</p>

<p align="center">
  <strong><a href="https://ciada.dev/demo/">Try it in your browser</a></strong> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/LANGUAGES.md">Languages</a> ·
  <a href="docs/GUIDE.md">Guide</a>
</p>

**Ciada** finds when every word and every sound in a recording starts and ends. Give it the audio and the text, and it works out the sounds by itself, with no pronunciation dictionary to download or fix. It runs offline on a laptop CPU, where an hour of audio takes about 20 seconds.

<p>
<a href="https://ciada.dev/demo/">
<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 610px) and (prefers-color-scheme: dark)" srcset="docs/assets/heard-still-compact-dark.svg">
  <source media="(prefers-reduced-motion: reduce) and (max-width: 610px)" srcset="docs/assets/heard-still-compact.svg">
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="docs/assets/heard-still-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/heard-still.svg">
  <source media="(max-width: 610px) and (prefers-color-scheme: dark)" srcset="docs/assets/heard-compact-dark.svg">
  <source media="(max-width: 610px)" srcset="docs/assets/heard-compact.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/heard-dark.svg">
  <img src="docs/assets/heard.svg" width="100%" alt="Four recordings, in English, Mandarin, Spanish and Russian. Each word lights up in the sentence and in the sound wave while it is said, with its start and end time.">
</picture>
</a>
</p>

Four real recordings with the times Ciada gave, at the speed they were spoken. [Hear them, or try your own](https://ciada.dev/demo/).

Use Ciada for subtitles, dubbing, voice bots, speech datasets and phonetics. If you already have a transcript from Whisper, it gives every word a precise time.

**#1 of 23 systems on [FA-Bench](https://www.olewave.com/en/leaderboard/fa-bench)**, the public leaderboard for English word timestamps, and first in all four of its tests (version 0.1.0, December 31, 2026; newer versions have not been tested there yet). Ciada also beat the Montreal Forced Aligner, the field's standard, in all ten languages we tried. [Scores and a note on tuning](docs/BENCHMARKS.md#fa-bench)

## Quick start

```sh
pip install ciada
curl -O https://ciada.dev/samples/en.mp3
ciada en.mp3 "The Internet combines elements of both mass
and interpersonal communication." en
```

```text
word             start     end   sounds
The               1.20    1.31   ð ə
Internet          1.31    1.70   ɪ n t ɚ n ɛ t
combines          1.70    2.20   k ə m b a ɪ n z
elements          2.20    2.64   ɛ l ə m ə n t s
…
```

The download is 13 MB, models included, and there is no PyTorch, Kaldi or GPU to set up. Ciada is Apache-2.0 and free for commercial use.

In Python:

```python
import ciada

result = ciada.align("clip.wav", "¿Dónde está la biblioteca?", "es")

for word in result.words:
    print(word.text, word.start, word.end)

result.save("clip.srt")
```

Times are in seconds. Each word also has its `sounds` and an `end_margin`, which is how far off its end may be.

<details>
<summary>Subtitles, Praat and other files</summary>

The ending of the output file picks its format: `.srt`, `.vtt`, `.TextGrid` for Praat, `.json`, `.csv`, or `.txt` for Audacity labels.

```sh
ciada talk.mp3 script.txt en -o talk.srt -o talk.TextGrid
```

The [guide](docs/GUIDE.md) covers the rest. With [uv](https://docs.astral.sh/uv/), `uvx ciada talk.mp3 script.txt en` runs it without installing anything first.

</details>

<details>
<summary>In a web page, a voice bot, with Docker or in a notebook</summary>

| | |
| --- | --- |
| In a web page | `npm install @moglearn/ciada` ([notes](web/README.md)) |
| In a [Pipecat](https://github.com/pipecat-ai/pipecat) voice bot | `pip install pipecat-ciada`: word times for voices that have none ([notes](https://github.com/moglearn/pipecat-ciada)) |
| Docker | `docker run --rm -v "$PWD:/work" ghcr.io/moglearn/ciada clip.wav script.txt en -o clip.srt` |
| In a notebook | [ciada.ipynb](docs/ciada.ipynb) |

</details>

## Features

<p>
<picture>
  <source media="(max-width: 610px) and (prefers-color-scheme: dark)" srcset="docs/assets/abilities-compact-dark.png">
  <source media="(max-width: 610px)" srcset="docs/assets/abilities-compact.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/abilities-dark.png">
  <img src="docs/assets/abilities.png" width="100%" alt="Handles written numbers: 9400 in the script, said as ninety-four hundred. Catches skipped words: “modern” in “The modern Internet” is struck out because nobody said it. Shows its margin of error: “both” ends within 12 ms of the time given, “and”, which fades out, within 45 ms. Needs no dictionary: the Georgian word გამარჯობა and the sounds Ciada read, gamardʒɔba.">
</picture>
</p>

It also removes room echo, [runs in a web page](docs/GUIDE.md#in-a-web-page) and aligns [live speech](docs/GUIDE.md#live-audio).

<details>
<summary>Long recordings, skipped words, numbers, echo, many files, live audio</summary>

| | |
| --- | --- |
| **Long recordings** | An hour took 20 seconds and 1.3 GB of memory on an Apple M3 Pro. Speech that is not in the text is listed in `result.uncovered`. |
| **Skipped or extra words** | `check=True` marks words that were never said, in long recordings too, and lists extra speech, such as an "um". A skipped word that sounds like its neighbor can still be missed. |
| **Unread sentences** | Where a sentence of the text was not read, its words have no times: `start` and `end` are `None` and `said` is `False`. |
| **Wrong text** | `result.warning` is set when the text and the recording do not belong together. |
| **Numbers** | "$3.50", "1996" and "km/h" can stay as written, in 29 languages. Japanese numbers are read one way. |
| **Echo** | Room echo is detected and removed. Echoey recordings take about a third longer. |
| **Many files** | `ciada.align_each(pairs, "es")` runs several at once. A broken file comes back as an error, and the rest continue. |
| **Live audio** | `ciada.Live` aligns while the audio arrives. A word is usually final about 0.7 seconds after it was said. This part is experimental. |

In the hour-long test, 341 clips were joined with half a second of silence between them, and all but 9 of the 7,207 words that were read landed inside their own clip. Memory and time grow evenly with the length: 9.8 hours in one file took 5 minutes and 7.2 GB.

On meetings recorded by a table microphone, 89.6% of word edges fell within 25 ms of where Ciada puts them on the speaker's own headset recording, against 89.2% without removing the echo.

</details>

## Benchmarks

**Ciada put 77.4% of word edges within 25 ms of where people marked them. On the same English recordings, WhisperX put 42.8%.** That is WhisperX's alignment step with its default model. At a looser 100 ms it is 99.7% against 94.8%. [English and French, clean and noisy](docs/BENCHMARKS.md#whisperx)

**One Ciada model beat ten MFA models.** The Montreal Forced Aligner (MFA) has a separate model and dictionary for each language. Ciada used the same 15 MB for all ten and was ahead in every one.

<p>
<picture>
  <source media="(max-width: 610px) and (prefers-color-scheme: dark)" srcset="docs/assets/accuracy-compact-dark.png">
  <source media="(max-width: 610px)" srcset="docs/assets/accuracy-compact.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/accuracy-dark.png">
  <img src="docs/assets/accuracy.png" width="100%" alt="Ahead in all ten languages. Word edges within 25 ms of the reference: Ciada 82.4%, Montreal Forced Aligner 72.1%. Mandarin 91.3 and 80.3. Korean 87.6 and 76.3. German 86.5 and 73.4. French 86.4 and 81.7. Swedish 82.9 and 70.2. Dutch 82.6 and 65.2. Brazilian Portuguese 81.0 and 74.3. Thai 78.9 and 71.6. English 76.7 and 68.2. Italian 69.9 and 59.9.">
</picture>
</p>

**In French, Ciada agreed with a trained phonologist more often than another person did:** on 82.5% of word edges, against 74.2%. Two people had marked these recordings, and Ciada agreed with the second one on 73.3%. [About this test](docs/BENCHMARKS.md#against-people)

**With people talking in the background, Ciada is still more accurate than MFA is on clean recordings:** 77.8% against 71.8%. Ciada was trained with the two kinds of noise in the chart, and the other aligners were used as released.

<p>
<picture>
  <source media="(max-width: 610px) and (prefers-color-scheme: dark)" srcset="docs/assets/resilience-compact-dark.png">
  <source media="(max-width: 610px)" srcset="docs/assets/resilience-compact.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/resilience-dark.png">
  <img src="docs/assets/resilience.png" width="100%" alt="Resilient to noise. Word edges within 25 ms, average of ten languages. Ciada: clean 82.2%, people talking 77.8%, hiss 79.4%. Montreal Forced Aligner: 71.8%, 57.4%, 55.4%. Meta MMS aligner: 41.1%, 40.0%, 40.4%.">
</picture>
</p>

**Ciada was about seven times as fast as MFA and eight times as fast as WhisperX in this test.** Most of MFA's time here appears to be startup, so on a large collection Ciada is about twice as fast as MFA.

<p>
<picture>
  <source media="(max-width: 610px) and (prefers-color-scheme: dark)" srcset="docs/assets/speed-15-compact-dark.png">
  <source media="(max-width: 610px)" srcset="docs/assets/speed-15-compact.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/speed-15-dark.png">
  <img src="docs/assets/speed-15.png" width="100%" alt="Fast, without a GPU. Times real time on an Apple M3 Pro. Ciada, several recordings at once, 330, Montreal Forced Aligner 45, WhisperX 39, Meta MMS aligner 20, Qwen3-ForcedAligner 19. One small model. Ciada, every language, 15 MB. Montreal Forced Aligner, English, 93 MB. WhisperX, English, 378 MB. Meta MMS aligner 1.26 GB. Qwen3-ForcedAligner 1.84 GB.">
</picture>
</p>

<details>
<summary>How all of this was measured</summary>

**Accuracy.** We used recordings that do not name MFA as the source of their word edges. Both systems got the audio and the plain words. MFA 3.4.5 used its released model and dictionary for each language and its own letter-to-sound model for words the dictionary did not have. Dutch has no such model, so there the missing words got Ciada's sounds. MFA was run with two speaker settings and the better one counts.

Some of the sets were marked by hand from the start. Waxholm, IFA, C-COST and the Seoul Corpus began with a different automatic aligner and were corrected by hand. MARC-Fr was marked by sound, and its word edges are probably derived from those. The maker of Databaker does not say how its marks were made, but their positions fit manual placement. Mandarin is one speaker in a studio, and Dutch and Portuguese have two speakers each. Our Dutch spelling rules were corrected on half of the Dutch recordings. On the other half Ciada gets 82.0 and MFA 64.2.

We do not use WildPhonemes as a main test because its reference marks were initialized from MFA and BFA output. On its held-out half, Ciada scores 81.1 and MFA 76.8 over 11 languages, with MFA slightly ahead in Korean, Russian and Thai by less than the uncertainty.

Mandarin is Databaker, Korean the Seoul Corpus (40 speakers in conversation), German and English LeaP (7 and 4 native speakers), French MARC-Fr (35 speakers), Swedish Waxholm (68), Dutch IFA, Brazilian Portuguese FalaBrasil, Thai C-COST (49, reading and interviews) and Italian LaMIT (4). [More on the sets and the scoring](docs/BENCHMARKS.md)

**Noise.** We mixed the noise into 570 of these recordings, up to 60 per language, 10 dB under the speaker. Ciada came first in all ten languages every time.

Meta's aligner was trained to recognize words, and it does better when the limit is looser: 92.0% of its edges on the clean recordings are within 100 ms, against 98.1% for Ciada and 96.1% for MFA. [Every language](docs/BENCHMARKS.md#noise)

**Speed and size**

| 30 minutes of speech on an Apple M3 Pro | Time | Peak memory of one process |
| --- | ---: | ---: |
| **Ciada**, several recordings at once | **5.4 s** | **0.6 GB** |
| **Ciada**, one at a time | 9.2 s | 0.5 GB |
| MFA 3.4.5, six processes | 40.6 s | 1.8 GB |
| WhisperX 3.8.6, its alignment step | 39.9 s for 26 minutes | 2.1 GB |
| Meta's MMS aligner, all cores | 77.7 s for 26 minutes | 3.2 GB |
| Qwen3-ForcedAligner-0.6B, eight at once | 82.0 s for 26 minutes | 5.5 GB |

These are 162 English recordings from FLEURS, timed from launch. About 31 of MFA's 41 seconds go to starting up, so on a large collection the gap narrows to roughly double. The last three were timed on another 162 of these recordings, where Ciada ran at the same rate. They were made with a GPU in mind: on this laptop's, Meta's reached 50 times real time. [How it was timed](docs/BENCHMARKS.md#speed)

Ciada's 15 MB holds everything it needs for all its languages. MFA's 93 MB is its English model and dictionary, and WhisperX's 378 MB its default English model.

</details>

## Languages

**Works with any written language.** A new one needs no dictionary, no training and no hand-marked audio, because the speech model is the same for every language. On seven languages that were not in its training data, Ciada placed 80.7% of word edges within 25 ms. Meta's 1.26 GB aligner, which is built for recognizing words, placed 40.0%. [How that was tested](docs/BENCHMARKS.md#unseen-languages)

<p>
<picture>
  <source media="(max-width: 610px)" srcset="docs/assets/names-compact.png">
  <img src="docs/assets/names.png" width="100%" alt="1,000+ languages, between the names of the 102 with spelling rules, each written in its own language.">
</picture>
</p>

The 102 languages named here have their own spelling rules, and any other is read letter by letter. [How each one was checked](docs/LANGUAGES.md)

<details>
<summary>Chinese, Japanese, Thai, languages without rules, and your own sounds</summary>

Chinese characters, kanji and Thai word splitting need one more package:

```sh
pip install "ciada[zh]"     # also: yue, ja, th, or all
```

For a language without rules, pass its code. Scripts other than Latin need `ciada[any]`. On field recordings of 7 languages that have no reader and were not in the training data, 80.7% of word edges fell within 25 ms, against 81.8% with the linguists' own phonetic transcription. We chose the letter values with these recordings in view, so expect a little less on a new language. Accuracy is lower where spelling is far from sound.

You can also pass the sounds of each word as IPA. No reader is used then.

```python
ciada.align("clip.wav", "guten Morgen", sounds=[["ɡ", "uː", "t", "ə", "n"], ["m", "ɔ", "ɐ", "ɡ", "ə", "n"]])
```

Nineteen of the 102 have been compared with word edges that people placed or corrected, and the rest by how well the reading fits real recordings.

</details>

## Limits

- Ciada does not transcribe. It needs the words.
- The accuracy figures are for words. We have not published any for single sounds.
- Danish, Irish, Welsh and Norwegian are the weakest readers we know of.
- Lao, Burmese and Khmer are written without spaces, so each stretch between spaces gets one time. Pass a list of words to get one for each.
- In very echoey rooms, `result.warning` is sometimes set for the right text.

## Add-on: pronunciation scoring

<p>
<a href="https://github.com/moglearn/pronunciada">
  <picture>
    <source media="(max-width: 610px)" srcset="docs/assets/addon-compact.png">
    <img src="docs/assets/addon.png" width="100%" alt="Ciada, 15 MB, finds when each sound was said. Plus Pronunciada, 20 MB, scores how well each sound was said.">
  </picture>
</a>
</p>

[Pronunciada](https://github.com/moglearn/pronunciada) is a 20 MB add-on model for Ciada that grades pronunciation in 35 languages. It picks up from what Ciada heard and scores every sound, every word and the whole sentence. `pip install pronunciada` brings both.

## Credits

The speech model is derived from [ZIPA](https://github.com/lingjzhu/zipa) small (CC BY 4.0). [TRAINING-DATA.md](docs/TRAINING-DATA.md) lists the recordings the models learned from. The English reader was trained on the CMU Pronouncing Dictionary, copyright Carnegie Mellon University. The sample recordings are from FLEURS (CC BY 4.0). This project uses the universal romanizer software 'uroman' written by Ulf Hermjakob, USC Information Sciences Institute (2015-2020).

Ciada is [Apache-2.0](LICENSE). To cite it, use [CITATION.cff](CITATION.cff).
