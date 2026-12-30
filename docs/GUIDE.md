# Guide

Python 3.10 or later on macOS, Linux or Windows. The models are inside the package, so nothing is downloaded after the install.

```sh
pip install ciada
```

Or run it once without installing, with [uv](https://docs.astral.sh/uv/):

```sh
uvx ciada clip.wav "what was said" en
```

## Step by step

[Word timestamps for a transcript](https://ciada.dev/guides/word-timestamps/)

[A transcript as SRT subtitles](https://ciada.dev/guides/transcript-to-srt/)

[A Praat TextGrid from audio and text](https://ciada.dev/guides/praat-textgrid/)

[Moving from the Montreal Forced Aligner](https://ciada.dev/guides/mfa-alternative/)

## From a terminal

```sh
ciada clip.wav "¿Dónde está la biblioteca?" es
ciada talk.mp3 script.txt en -o talk.srt -o talk.TextGrid
```

The text can be written in the command or kept in a file. Without `-o` a table is printed. File kinds are `.srt`, `.vtt`, `.TextGrid`, `.json`, `.csv`, and `.txt` for Audacity labels. WAV, FLAC, Ogg and MP3 are read directly.

## From Python

```python
import ciada

result = ciada.align("clip.wav", "¿Dónde está la biblioteca?", "es")

for word in result.words:
    print(word.text, word.start, word.end, word.end_margin)
    for sound in word.sounds:
        print("   ", sound.ipa, sound.start, sound.end)

result.save("clip.srt")
```

Times are in seconds. The margin is how far off an edge may be. In our tests, three edges in four were inside theirs. Where a whole passage of the text was not read, its words have no times: `start` and `end` are `None` and `said` is `False`. Single skipped words are only looked for with [`check=True`](#checking-the-text). The audio can also be an array of samples with its rate, `(samples, 44100)`.

## Any other language

Give its two- or three-letter code. This is Yucatec Maya:

```sh
ciada clip.wav script.txt yua
```

No training or dictionary is needed. The speech model is the same for every language, and a language without a reader is read letter by letter. If it is not written in Latin letters, install `ciada[any]` first.

`ciada.languages()` lists the 102 languages that have a reader.

## Checking the text

```python
result = ciada.align("clip.wav", text, "en", check=True)

# set when text and audio do not belong together
print(result.warning)

# words that were never said
print([w.text for w in result.words if not w.said])

# speech the text does not have: an "um", a word said twice
for x in result.extra:
    print(x.start, x.end, x.sounds, x.before)
```

A word that was not said can still be missed when it sounds like its neighbor, and so can a word that was misread as a similar one.

`x.sounds` is what it sounded like, in IPA, and `x.before` is the place in the script, counting words from 0. Extra speech gets its own time, so the words beside it are placed better too. In our practice recordings 9 of 10 pieces with six or more sounds were found, 6 of 10 "um"s and "uh"s, and a third of the words with one or two sounds. A text with nothing missing gave three or four finds in 1,000 words. `check=True` takes a little under twice as long.

## Many recordings

```python
if __name__ == "__main__":
    # any number of (path, text) pairs
    for result in ciada.align_each(pairs, "en"):
        ...  # an alignment, or the error of that file
```

Several run at once, in processes of up to four each, and come back in order. `align_each` returns each result as soon as it is ready and takes the recordings a few at a time. By default there is one recording at a time for each core, at most 16, or one on a machine with two cores. `workers` sets another number. A file that cannot be read, or that crashes its process, comes back as an error, and the rest continue. `align_many` does the same and returns a list at the end.

## Live audio

```python
live = ciada.Live("el gato duerme en la cama", "es")

for chunk in microphone:           # 16 kHz samples
    for word in live.feed(chunk):  # words now final
        print(word.text, word.start, word.end)

rest = live.finish()
```

A word is usually final about 0.7 seconds after it was said. Decided that early, about one word in 90 lies more than 0.1 seconds from where `align` puts it on the same recording. This part is experimental.

## Matching a corpus with tight marks

Some corpora mark a word right where the sound stops, and cut their files at the first and last word. `tightened()` moves edges beside a pause 10 ms into the word, and takes a first or last word within 0.1 seconds of the file's end to that end.

```python
result = ciada.align("clip.wav", text, "en").tightened()
```

Corpora also differ on where a word starts that begins with p, b, t, d, k or g after a pause. The lips or the tongue close before anything is heard. Buckeye counts part of that silence as the word, TIMIT does not. `closure` moves such starts earlier, and `start=0` leaves the other starts where they are:

```python
result = ciada.align("clip.wav", text, "en").tightened(start=0, closure=0.025)
```

## Your own pronunciations

```python
ciada.align("clip.wav", "guten Morgen", sounds=[
    ["ɡ", "uː", "t", "ə", "n"],
    ["m", "ɔ", "ɐ", "ɡ", "ə", "n"],
])
```

One list of IPA sounds per word. No reader is used, so any language works.

## Chinese, Japanese, Thai and other scripts

```sh
pip install "ciada[zh]"     # Mandarin
pip install "ciada[yue]"    # Cantonese
pip install "ciada[ja]"     # Japanese
pip install "ciada[th]"     # Thai
pip install "ciada[any]"    # languages without a reader, in other scripts
pip install "ciada[all]"    # all of these
```

## In a web page

```js
import { load } from "@moglearn/ciada";

const ciada = await load();
const { result, files } = await ciada.align(file, "what was said", "en");
```

This is what the [demo](https://ciada.dev/demo/) runs. The page must be served with the headers `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.

## Docker

```sh
docker run --rm -v "$PWD:/work" \
  ghcr.io/moglearn/ciada \
  clip.wav script.txt en -o clip.srt
```

## Limits

Ciada does not transcribe. If you do not have the words, run a speech recognizer first and align what it wrote.

Nineteen of the 102 languages have been compared with word edges that people placed or corrected. For the others we know that the reading fits the audio, not how close the times are. Accuracy is lower where spelling is far from sound. Danish, Irish, Welsh and Norwegian are the weakest readers we know of.
