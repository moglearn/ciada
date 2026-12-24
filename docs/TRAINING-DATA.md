# Training data

Everything the released models learned from. No recordings of the ten sets in the [benchmarks](BENCHMARKS.md), of TIMIT, of Buckeye or of WildPhonemes' held-out half were used in training. Some of those sets did play a part in choices, which are listed at the end. The base speech model, ZIPA, used Buckeye only as a test set, and [its paper](https://arxiv.org/abs/2505.23170) does not list TIMIT.

## Recordings

| Set | Languages | Who marked the times | License |
|---|---|---|---|
| WildPhonemes, practice half (Common Voice recordings) | 14 | corrected by people | CC0 |
| [NB Tale](https://www.nb.no/sprakbanken/en/resource-catalogue/oai-nb-no-sbr-31/) | Norwegian | people | CC0 |
| [DoReCo](https://doreco.huma-num.fr/), the sets with CC BY annotations | 28 small languages | word starts corrected by people | CC BY 4.0 (annotations) |
| [Layla Witheeb](https://doi.org/10.17632/v9n7g7ns49.1) | Jordanian Arabic | corrected by people | CC BY 4.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | about 100 | software | CC BY 4.0 |
| [LibriSpeech](https://www.openslr.org/12), dev-clean and dev-other | English | software | CC BY 4.0 |
| [AISHELL-3](https://www.openslr.org/93) | Mandarin | software | Apache 2.0 |

Copies of these recordings with noise, music, other voices and rooms added were used as well. The added sounds come from:

| Set | What was used | License |
|---|---|---|
| [MUSAN](https://www.openslr.org/17) | noise, music and speech, only the files that are in the public domain or CC BY | CC BY 4.0 (the collection) |
| [Room Impulse Response and Noise Database](https://www.openslr.org/28) | simulated small and medium rooms | Apache 2.0 |

"Software" means the Montreal Forced Aligner's released models or earlier versions of Ciada placed the marks. The networks were first trained to copy a larger Ciada model that learned from the same recordings. In a last round, all of them were trained together on the noisy copies: for English on the marks and on what the earlier version of Ciada answers for the clean recording, and for the other languages mostly on the latter. The released files are the average of several such rounds and the version before them.

## Models and word lists

- The speech model is a smaller version of [ZIPA small](https://huggingface.co/anyspeech/zipa-small-crctc-500k) (CC BY 4.0), trained further on the recordings above.
- The English letter model learned from the [CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict).
- Some of the earlier models used [XLS-R](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (Apache 2.0) to place marks.

## Recordings used to choose settings and models

Some settings were chosen by scores on practice recordings: DoReCo clips, the 160 TIMIT sentences that NLTK distributes (16 speakers, all from TIMIT's training part), 260 clips of Buckeye speakers s25 and s26, and 480 clips of the eight speakers in FA-Bench's Buckeye dev set. Speaker s25 is in FA-Bench's test set.

Some of the sets we report on were also looked at while Ciada was made:

- **Dutch (IFA) and Italian (LaMIT):** a new model was only kept if it lost no more than a point on them. The Dutch spelling rules were corrected on half of the IFA recordings.
- **French (MARC-Fr):** the rule for linking a final consonant to the next word was decided on it.
- **FA-Bench's Buckeye test speakers:** five of our models were scored on them, one of them a research model that is not released. The released one was chosen on practice recordings before its own score was known.
- **All ten sets** were scored more than once as the package changed.
