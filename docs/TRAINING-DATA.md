# Training data

Everything the released models learned from. No TIMIT, Buckeye, WildPhonemes held-out, IFA, Waxholm, LeaP, FalaBrasil or LaMIT recordings were used in training, so scores on those sets are on speech the models never saw. The base speech model, ZIPA, used Buckeye only as a test set, and [its paper](https://arxiv.org/abs/2505.23170) does not list TIMIT.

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

Copies of these recordings with noise, other voices and simulated rooms added were used as well.

"Software" means the Montreal Forced Aligner's released models or earlier versions of Ciada placed the marks. The final networks were trained to copy a larger Ciada model that learned from the same recordings.

## Models and word lists

- The speech model is a smaller version of [ZIPA small](https://huggingface.co/anyspeech/zipa-small-crctc-500k) (CC BY 4.0), trained further on the recordings above.
- The English letter model learned from the [CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict).
- Some of the earlier models used [XLS-R](https://huggingface.co/facebook/wav2vec2-xls-r-300m) (Apache 2.0) to place marks.

## Recordings used to choose settings

Some settings were chosen by scores on recordings that were not trained on: DoReCo clips kept aside, the 160 TIMIT sentences that NLTK distributes (16 speakers, all from TIMIT's training part), and 260 clips of Buckeye speakers s25 and s26. Speaker s25 is in FA-Bench's test set.
