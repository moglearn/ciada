<p align="center">
  <a href="https://ciada.dev/">
    <picture>
      <source media="(max-width: 610px)" srcset="docs/assets/cover-compact.jpg">
      <img src="docs/assets/cover.jpg" width="100%" alt="Ciada. Next-gen forced alignment, 102 languages, 21 MB model. A waveform with a line at every word edge.">
    </picture>
  </a>
</p>

<p align="center">
  <strong><a href="https://ciada.dev/demo/">Demo</a></strong> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#accuracy">Accuracy</a> ·
  <a href="docs/LANGUAGES.md">Languages</a> ·
  <a href="https://ciada.dev/docs/">Docs</a>
</p>

**Ciada** is a new forced aligner for general use. Give it a recording and the words that were said, and it returns when each word and each sound starts and ends. One 21 MB package covers 102 languages. It runs offline on a CPU and needs no pronunciation dictionary and no PyTorch.

```sh
pip install ciada
```

<picture>
  <source media="(max-width: 610px)" srcset="docs/assets/figures-compact.jpg">
  <img src="docs/assets/figures.jpg" width="100%" alt="More accurate than the Montreal Forced Aligner in 10 of 10 languages. 102 languages read from plain text. 200 times real time on an Apple M3 Pro CPU.">
</picture>

## What it can do

<picture>
  <source media="(max-width: 610px)" srcset="docs/assets/hour-compact.jpg">
  <img src="docs/assets/hour.jpg" width="100%" alt="An hour of audio in 29 seconds. 341 English recordings joined into one and aligned in one go on a laptop CPU. The script had 150 words that nobody read. Ciada marked all 150 as never said, and none of the 7,207 that were.">
</picture>

<picture>
  <source media="(max-width: 610px)" srcset="docs/assets/abilities-compact.png">
  <img src="docs/assets/abilities.png" width="100%" alt="It keeps working when the room is loud: with people talking in the background Ciada placed 76.4% of word edges within 25 ms and MFA 57.4%. No dictionary to install: Hindi, Georgian, Vietnamese, Amharic, Welsh and Greek words with the sounds Ciada read. The recording decides: two readers said 9400 as ninety-four hundred and as nine thousand four hundred, and Ciada followed each. It finds words nobody said: two added words come back struck out. It tells you how sure it is: each edge has a margin in milliseconds.">
</picture>

It also takes room echo out before aligning, [runs in a web page](https://ciada.dev/demo/), and can align [while someone is speaking](https://ciada.dev/docs/). [How to use each of these](#real-recordings)

## Accuracy

The Montreal Forced Aligner (MFA) is the usual tool for this job. We compared the two on ten languages, using recordings whose word edges were not made with MFA. Ciada put **82.4%** of word edges within 25 milliseconds of the reference and MFA **72.1%**. Ciada was ahead in all ten.

<picture>
  <source media="(max-width: 610px)" srcset="docs/assets/chart-mfa-compact.png">
  <img src="docs/assets/chart-mfa.png" width="100%" alt="Word edges within 25 ms, Ciada and MFA. Mandarin 91.0 and 80.3. Korean 87.3 and 76.3. French 86.8 and 81.7. German 86.6 and 73.4. Swedish 83.1 and 70.2. Dutch 82.8 and 65.2. Brazilian Portuguese 80.7 and 74.3. Thai 79.3 and 71.6. English 77.0 and 68.2. Italian 69.6 and 59.9. Average 82.4 and 72.1.">
</picture>

<details>
<summary>How it was measured</summary>

Both systems got the audio and the plain words. MFA 3.4.5 used its released model and dictionary for each language and its own letter-to-sound model for words the dictionary did not have. Dutch has no such model, so there the missing words got Ciada's sounds. MFA was run with two speaker settings and the better one counts.

Some of the sets were marked by hand from the start. Waxholm, IFA and C-COST began with a different automatic aligner and were corrected by hand. MARC-Fr was marked by sound, and its word edges are probably derived from those. The maker of Databaker does not say how its marks were made, but their positions fit manual placement. Mandarin is one speaker in a studio, and Dutch and Portuguese have two speakers each.

We do not use WildPhonemes as a main test because its reference marks were initialized from MFA and BFA output. On its held-out half, Ciada scores 81.2 and MFA 76.8 over 11 languages, with MFA slightly ahead in Korean, Russian and Thai by less than the uncertainty.

[More on the sets and the scoring](https://ciada.dev/benchmarks/)

</details>

### In noise

We mixed two kinds of noise into 570 of these recordings, up to 60 per language, 10 dB under the speaker. Ciada was ahead in all ten languages in both.

| Word edges within 25 ms, average of ten languages | Ciada | MFA |
| --- | ---: | ---: |
| Clean | **82.2%** | 71.8% |
| Four people talking in the background | **76.4%** | 57.4% |
| Hiss | **79.6%** | 55.4% |

Ciada was trained with noise of these two kinds added to its recordings. MFA's released models were used as they are. [Every language](https://ciada.dev/benchmarks/)

### Speed and size

| 30 minutes of speech on an Apple M3 Pro | Time | Peak memory of one process |
| --- | ---: | ---: |
| **Ciada**, several recordings at once | **9.0 s** | **0.7 GB** |
| **Ciada**, one at a time | 12.0 s | 0.8 GB |
| MFA 3.4.5, six processes | 48.2 s | 1.8 GB |

These are 162 English recordings from FLEURS, timed from launch. About 32 of MFA's 48 seconds go to starting up, so on a large collection the gap narrows to roughly double. Ciada's model files are 21 MB in all.

## Quick start

```sh
pip install ciada
curl -fLO https://ciada.dev/samples/en.mp3
ciada en.mp3 "The Internet combines elements of both mass and interpersonal communication." en
```

```text
word             start     end   sounds
The               1.19    1.31   ð ə
Internet          1.31    1.70   ɪ n t ɚ n ɛ t
combines          1.70    2.20   k ə m b a ɪ n z
elements          2.20    2.64   ɛ l ə m ə n t s
of                2.64    2.74   ʌ v
both              2.74    3.01   b o ʊ θ
mass              3.01    3.46   m æ s
and               3.50    3.80   ə n d
interpersonal     3.83    4.53   ɪ n t ɚ p ɚ s ə n ə l
communication.    4.53    5.23   k ə m j u n ə k e ɪ ʃ ə n
```

Name an output file and Ciada writes that kind: `.srt`, `.vtt`, `.TextGrid` for Praat, `.json`, `.csv`, or `.txt` for an Audacity label track. The text can also be a file.

```sh
ciada talk.mp3 script.txt en -o talk.srt -o talk.TextGrid
```

With [uv](https://docs.astral.sh/uv/), `uvx ciada talk.mp3 script.txt en` runs it without installing anything first.

From Python:

```python
import ciada

result = ciada.align("clip.wav", "¿Dónde está la biblioteca?", "es")

for word in result.words:
    print(word.text, word.start, word.end, word.end_margin)
    for sound in word.sounds:
        print("   ", sound.ipa, sound.start, sound.end)

result.save("clip.srt")
```

Times are in seconds. Each edge has a margin, which says how far off it may be. On recordings marked by hand, about four edges in five were inside it.

## Languages

Ciada reads all 102 languages of the [FLEURS](https://huggingface.co/datasets/google/fleurs) set. Nineteen have been compared with word edges a person placed. The rest were read from their spelling rules and compared only with how well the reading fits real recordings. [docs/LANGUAGES.md](docs/LANGUAGES.md) lists every language and how far it has been checked. [docs/TRAINING-DATA.md](docs/TRAINING-DATA.md) lists the recordings the models learned from.

Chinese characters, kanji and Thai word splitting need one more package:

```sh
pip install "ciada[zh]"     # also: yue, ja, th, or all
```

Any other language is read letter by letter if you pass its code. Scripts other than Latin need `ciada[any]` for this. On field recordings of 28 languages with no reader, 83.5% of word edges fell within 25 ms, against 84.4% with the linguists' own phonetic transcription. It does badly where spelling is far from sound.

You can also pass the sounds of each word as IPA. No reader is used then.

```python
ciada.align("clip.wav", "guten Morgen", sounds=[["ɡ", "uː", "t", "ə", "n"], ["m", "ɔ", "ɐ", "ɡ", "ə", "n"]])
```

## Real recordings

**Long recordings.** Anything over 30 seconds is first matched roughly to its text and then aligned in pieces. Passages that were never read come back marked as not said, and speech the text does not have is listed in `result.uncovered`. An hour of audio took 29 seconds on an Apple M3 Pro and 3.3 GB of memory. In that test 341 clips were joined with half a second of silence between them, and all but one of the 7,207 words that were read landed inside its own clip.

**Wrong or missing words.** `result.warning` is set when the text and the recording do not seem to belong together. With `check=True`, single words that were never said come back with `said=False` and no times.

**Echo.** Room echo is found and taken out before alignment. On meetings recorded by a table microphone, 86.9% of word edges fell within 25 ms of where Ciada puts them on the speaker's own headset recording, against 85.9% without this step. Echoey recordings take about a third longer.

**Numbers.** "$3.50", "1996" and "km/h" can stay as written. Ciada tries the usual ways of saying them, in 30 languages, and the recording decides.

**Many files.** `ciada.align_many([(path, text), ...], "es")` runs several at once in separate processes and returns the results in order.

**Live audio.** `ciada.Live` aligns while the audio arrives, and a word is final about 0.6 seconds after it was said. This part is experimental. [How to use it](https://ciada.dev/docs/)

## Limits

- Ciada does not transcribe. It needs the words.
- Danish, Irish, Welsh and Norwegian are the weakest readers we know of.
- Lao, Burmese and Khmer are written without spaces, so each stretch between spaces gets one time. Pass a list of words to get one for each.
- In very echoey rooms, `result.warning` is sometimes set for the right text.

## Other ways to run it

| | |
| --- | --- |
| In a web page | `npm install @moglearn/ciada` ([notes](web/README.md)) |
| Docker | `docker run --rm -v "$PWD:/work" ghcr.io/moglearn/ciada clip.wav script.txt en -o clip.srt` |
| In a notebook | [ciada.ipynb](docs/ciada.ipynb) |

## Pronunciada

<a href="https://github.com/moglearn/pronunciada">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pronunciada-dark.svg">
    <img src="docs/assets/pronunciada-light.svg" width="300" alt="Pronunciada">
  </picture>
</a>

[Pronunciada](https://github.com/moglearn/pronunciada) scores pronunciation. It is being rebuilt as an extension of Ciada.

## Credits

The speech model is cut down from [ZIPA](https://github.com/lingjzhu/zipa) small (CC BY 4.0). The English reader was taught from the CMU Pronouncing Dictionary, copyright Carnegie Mellon University. The sample recordings are from FLEURS (CC BY 4.0). This project uses the universal romanizer software 'uroman' written by Ulf Hermjakob, USC Information Sciences Institute (2015-2020).

Ciada is [Apache-2.0](LICENSE). To cite it, use [CITATION.cff](CITATION.cff).
