# An alternative to the Montreal Forced Aligner

Ciada needs no pronunciation dictionary and no separate model for each language. It installs with pip and writes Praat TextGrids.

<!-- comparison -->

## Aligning a folder

With MFA you download a dictionary and a model for the language first:

```sh
mfa model download dictionary english_mfa
mfa model download acoustic english_mfa
mfa align corpus english_mfa english_mfa aligned
```

Ciada works on the same folder, with a `.lab` file beside each recording:

```python
from pathlib import Path

import ciada

if __name__ == "__main__":
    recordings = sorted(Path("corpus").rglob("*.wav"))
    pairs = [(r, r.with_suffix(".lab").read_text(encoding="utf-8")) for r in recordings]
    for r, result in zip(recordings, ciada.align_each(pairs, "en")):
        if isinstance(result, Exception):
            print(r, result)
        else:
            result.save(r.with_suffix(".TextGrid"))
```

## What is different

The sounds are in IPA, in a tier called `sounds`. MFA calls its tier `phones`, and some of its dictionaries use other symbols, such as ARPABET.

Ciada does not adapt to a speaker, so it makes no difference how the files are grouped. It takes one text for each recording. MFA can also read a TextGrid with a tier for each speaker.

Words that are missing from a dictionary are not a special case, because there is no dictionary.

## When MFA is the better choice

MFA can train a model on your own corpus and adapt one to your speakers. Ciada cannot be trained by its users.

If your results have to be comparable with earlier work that used MFA, or with the symbols of a particular dictionary, stay with MFA.

On WildPhonemes, a set of crowd recordings, MFA was slightly ahead in Korean, Russian and Thai, by less than the uncertainty. Ciada was ahead over all 11 languages, 81.1% to 76.8%.

## How they were compared

Both had the audio and the plain words of the same recordings, in ten languages. The references do not come from MFA, and MFA was run with two speaker settings, of which the better one counts.

The times are for half an hour of speech on an Apple M3 Pro, with several recordings at once. MFA spends most of that short test starting up. On a large collection, Ciada is about twice as fast.

[The benchmarks](https://ciada.dev/benchmarks/)
