# Make a Praat TextGrid from a recording and its text

Ciada marks every word and every sound, and writes a TextGrid that opens in Praat. It works in more than 1,000 languages without a pronunciation dictionary.

## One recording

```sh
pip install ciada
ciada talk.wav script.txt en -o talk.TextGrid
```

The TextGrid has two interval tiers. `words` holds the text as you wrote it, and `sounds` holds the sounds in IPA.

## A folder of recordings

This expects a text file with the same name beside each recording, such as `a.wav` and `a.txt`.

```python
from pathlib import Path

import ciada

if __name__ == "__main__":
    recordings = sorted(Path("corpus").rglob("*.wav"))
    pairs = [(r, r.with_suffix(".txt").read_text(encoding="utf-8")) for r in recordings]
    for r, result in zip(recordings, ciada.align_each(pairs, "en")):
        if isinstance(result, Exception):
            print(r, result)
        else:
            result.save(r.with_suffix(".TextGrid"))
```

A file that cannot be read is reported, and the rest continue.

## As a table

```sh
ciada talk.wav script.txt en -o talk.csv
```

The CSV has one row for each word, with its start, end, sounds, and how far off each edge may be.

## Your own transcription

Ciada reads the sounds from the spelling. If you have them already, pass them and no reader is used:

```python
ciada.align("clip.wav", "guten Morgen", sounds=[["ɡ", "uː", "t", "ə", "n"], ["m", "ɔ", "ɐ", "ɡ", "ə", "n"]])
```

## Checking the marks

In ten languages, 82.4% of word edges were within 25 milliseconds of the reference, against 72.1% for the Montreal Forced Aligner. For measurements where a few milliseconds matter, look at the marks in Praat before you use them. [How it was measured](https://ciada.dev/benchmarks/)
