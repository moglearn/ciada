# Word timestamps for a transcript you already have

Ciada takes a recording and its text, and gives every word a start and an end. It runs on an ordinary computer, and nothing is uploaded.

## In your browser

The [demo](https://ciada.dev/demo/#own) takes a recording and its text, and gives the times as a table, JSON or CSV. The recording stays on your device.

## In Python

```sh
pip install ciada
```

```python
import ciada

result = ciada.align("talk.mp3", "The Internet combines elements of both mass and interpersonal communication.", "en")

for word in result.words:
    print(word.text, word.start, word.end)
```

Times are in seconds. In ten languages, 82.4% of word edges were within 25 milliseconds of the reference. [How it was measured](https://ciada.dev/benchmarks/)

## From a terminal

```sh
ciada talk.mp3 script.txt en -o talk.json -o talk.csv
```

The text can also be written in the command, in quotes.

## After speech recognition

Ciada does not transcribe. Give it the text that Whisper or another recognizer wrote, and it finds the times. With the `whisper` package:

```python
heard = whisper.load_model("base").transcribe("talk.mp3")
result = ciada.align("talk.mp3", heard["text"], "en")
```

Where the recognizer misheard a word, the time belongs to what was said in its place.

## Long recordings

An hour of speech took 20 seconds and 1.3 GB of memory on an Apple M3 Pro. Speech that is missing from the text is listed in `result.uncovered`.

## Words that were never said

```python
result = ciada.align("talk.mp3", text, "en", check=True)

print([word.text for word in result.words if not word.said])
```

These words have no times: their `start` and `end` are `None`.

## Languages

Ciada has rules for [102 languages](https://ciada.dev/languages/) and reads any other written language letter by letter. It is the same model for all of them, so there is nothing more to download.
