# Guide

Python 3.10 or later on macOS, Linux or Windows. The models are inside the package, so nothing is downloaded after the install.

```sh
pip install ciada
```

Or run it once without installing, with [uv](https://docs.astral.sh/uv/):

```sh
uvx ciada clip.wav "what was said" en
```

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

Times are in seconds. The audio can also be an array of samples with its rate, `(samples, 44100)`.

## Is the text right?

```python
result = ciada.align("clip.wav", text, "en", check=True)

result.warning                                # set when text and audio do not belong together, or most of the text was not found
[w.text for w in result.words if not w.said]  # words that were never said
for x in result.extra:                        # speech the text does not have: an "um", a word said twice
    print(x.start, x.end, x.sounds, "before word", x.before)
```

`x.sounds` is what it sounded like, in IPA. Extra speech gets its own time, so the words beside it are placed better too. In our practice recordings 9 of 10 pieces with six or more sounds were found, 6 of 10 "um"s and "uh"s, and a third of the words with one or two sounds. A text with nothing missing gave three or four finds in 1,000 words. `check=True` takes a little under twice as long.

## Many recordings

```python
if __name__ == "__main__":
    pairs = ((path, text) for path, text in corpus)          # any number of them
    for result in ciada.align_each(pairs, "en", workers=8):  # an Alignment, or the error of that file
        ...
```

Several run at once, in processes of up to four each, and come back in order. `align_each` hands over each result as soon as it is ready and takes the recordings a few at a time. By default there is one recording at a time for each core, at most 16, and on a machine with two cores just one; `workers` sets another number. A file that cannot be read, or that takes its process down, comes back as an error, and the rest carry on. `align_many` does the same and returns a list at the end.

## While the audio arrives

```python
live = ciada.Live("el gato duerme en la cama", "es")

for chunk in microphone:            # 16 kHz samples, any size
    for word in live.feed(chunk):   # words that are now final
        print(word.text, word.start, word.end)

rest = live.finish()
```

A word is final about 0.6 seconds after it was said. This part is experimental.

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

The page must be served with the headers `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.

## Docker

```sh
docker run --rm -v "$PWD:/work" ghcr.io/moglearn/ciada clip.wav script.txt en -o clip.srt
```
