# Benchmarks

Ciada and the Montreal Forced Aligner (MFA), on recordings whose word edges were made without either of them. The figures are the share of word starts and ends within 25 ms of the reference, in percent.

| Language | Recordings | Ciada | MFA 3.4.5 | Difference |
| --- | --- | ---: | ---: | ---: |
| Mandarin | Databaker, 1 speaker | 91.3 | 80.3 | +11.0 |
| Korean | Seoul Corpus, 40 speakers, conversation | 87.6 | 76.3 | +11.3 |
| German | LeaP, 7 native speakers | 86.5 | 73.4 | +13.1 |
| French | MARC-Fr, 35 speakers | 86.4 | 81.7 | +4.7 |
| Swedish | Waxholm, 68 speakers | 82.9 | 70.2 | +12.7 |
| Dutch | IFA, 2 speakers | 82.6 | 65.2 | +17.4 |
| Brazilian Portuguese | FalaBrasil, 2 speakers | 81.0 | 74.3 | +6.7 |
| Thai | C-COST, 49 speakers, reading and interviews | 78.9 | 71.6 | +7.3 |
| English | LeaP, 4 native speakers | 76.7 | 68.2 | +8.5 |
| Italian | LaMIT, 4 speakers | 69.9 | 59.9 | +10.0 |
| **Average of 10** | | **82.4** | **72.1** | **+10.3** |

## Noise

The test uses 570 recordings from the ten sets above, up to 60 per language, with noise mixed in 10 dB below the speaker. “People talking” is four voices in other languages. “Hiss” is steady pink noise. The clean figures differ slightly from the main results because this is a sample. Ciada was trained with both kinds of noise. MFA’s released models were used unchanged.

Meta’s aligner is MMS_FA from torchaudio, a 1.26 GB model for over 1,100 languages, run as documented with uroman romanization. It was trained to recognize words, and its marks tend to begin late and end early. Half of its word starts are at least 33 ms late, so the gap narrows at looser limits.

| Language | Clean, Ciada | MFA | Meta | People talking, Ciada | MFA | Meta | Hiss, Ciada | MFA | Meta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| German | 85.9 | 74.0 | 47.1 | 84.5 | 70.2 | 46.1 | 84.9 | 69.3 | 47.0 |
| Mandarin | 89.8 | 80.0 | 36.6 | 83.4 | 67.9 | 36.8 | 83.0 | 68.3 | 36.3 |
| French | 86.1 | 81.9 | 43.1 | 80.2 | 57.2 | 41.1 | 82.4 | 43.6 | 41.2 |
| Brazilian Portuguese | 78.8 | 70.8 | 45.5 | 80.0 | 66.5 | 47.1 | 79.1 | 68.1 | 45.8 |
| Swedish | 83.4 | 69.1 | 30.5 | 77.7 | 51.4 | 28.0 | 80.3 | 59.5 | 29.1 |
| Thai | 82.7 | 75.1 | 32.4 | 77.5 | 60.2 | 33.0 | 81.2 | 61.3 | 34.0 |
| Dutch | 81.1 | 65.1 | 42.3 | 76.1 | 49.6 | 41.1 | 78.3 | 41.2 | 41.9 |
| English | 77.4 | 68.0 | 50.8 | 75.4 | 54.9 | 49.5 | 75.5 | 51.1 | 50.5 |
| Korean | 85.4 | 73.6 | 42.6 | 75.2 | 38.1 | 37.7 | 79.9 | 40.1 | 39.0 |
| Italian | 71.3 | 60.4 | 40.0 | 68.6 | 58.0 | 40.1 | 69.4 | 51.7 | 39.0 |
| **Average of 10** | **82.2** | **71.8** | **41.1** | **77.8** | **57.4** | **40.0** | **79.4** | **55.4** | **40.4** |

The same averages at three limits:

| | Within 25 ms | 50 ms | 100 ms |
| --- | ---: | ---: | ---: |
| Ciada, clean | 82.2 | 93.8 | 98.1 |
| MFA, clean | 71.8 | 89.6 | 96.1 |
| Meta MMS, clean | 41.1 | 71.3 | 92.0 |
| Ciada, people talking | 77.8 | 90.8 | 96.6 |
| MFA, people talking | 57.4 | 74.4 | 85.6 |
| Meta MMS, people talking | 40.0 | 69.9 | 90.6 |
| Ciada, hiss | 79.4 | 92.2 | 97.2 |
| MFA, hiss | 55.4 | 72.5 | 83.6 |
| Meta MMS, hiss | 40.4 | 70.4 | 91.5 |

## Against people

[CoRéFO](https://osf.io/8f7x4/) has French Common Voice recordings that two people marked: a linguistics student, and then a trained phonologist on part of them. The test uses the 123 recordings where both wrote the same words, 8 minutes and 2,246 word edges from two speakers. None of them was in Ciada's training data. The figures are the share of word edges that agree within the limit. Both people corrected the same automatic marks, which helps them agree, most of all at 10 ms. This is one language and one pair of people.

| | Within 10 ms | 25 ms | 50 ms | 100 ms |
| --- | ---: | ---: | ---: | ---: |
| Ciada and the phonologist | 37.9 | 82.5 | 95.6 | 99.2 |
| Ciada and the student | 35.0 | 73.3 | 93.2 | 99.0 |
| The two people | 45.4 | 74.2 | 93.4 | 98.7 |

## WhisperX

WhisperX transcribes with Whisper and then places the words with its own alignment step. That step (version 3.8.6, with its default model for each language) was given the words and run on the English and French recordings of the noise test, 53 and 45 of them. The figures are the share of word edges within the limit. Its word starts tend to come late, by 42 ms in English and 61 ms in French at the median, so the gap narrows at looser limits.

| Recordings | Within 25 ms, Ciada | WhisperX | 50 ms, Ciada | WhisperX | 100 ms, Ciada | WhisperX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English, clean | 77.4 | 42.8 | 94.3 | 71.2 | 99.7 | 94.8 |
| English, people talking | 75.4 | 33.9 | 93.4 | 59.7 | 99.0 | 81.4 |
| English, hiss | 75.5 | 39.7 | 93.9 | 67.6 | 99.4 | 90.8 |
| French, clean | 86.1 | 22.1 | 94.3 | 48.9 | 98.0 | 86.5 |
| French, people talking | 80.2 | 17.0 | 90.1 | 38.9 | 94.8 | 72.1 |
| French, hiss | 82.4 | 19.1 | 91.9 | 44.3 | 95.9 | 79.7 |

## FA-Bench

[FA-Bench](https://www.olewave.com/en/leaderboard/fa-bench) is a public leaderboard for word timestamps in English, run by Olewave. Ciada ranked #1 of 23 systems on December 31, 2026, and came first in each of the four tests. Olewave ran version 0.1.0 itself on TIMIT and Buckeye recordings, clean and with reverb, noise, music or babble. Newer versions have not been tested there yet.

| Word timestamp F1 | Ciada 0.1.0 | Quebec, second place |
| --- | ---: | ---: |
| TIMIT, clean | 0.799 | 0.780 |
| TIMIT, noisy | 0.788 | 0.763 |
| Buckeye, clean | 0.804 | 0.792 |
| Buckeye, noisy | 0.779 | 0.744 |
| **Average** | **0.792** | **0.770** |

The score is the word timestamp F1 at 20 ms, from 0 to 1. No TIMIT or Buckeye audio was used in training. Earlier versions of the model were partly chosen by their scores on one speaker of the Buckeye test set, and five models were scored on the Buckeye test speakers during development. The released model and its settings were chosen on the Buckeye development set and on TIMIT training sentences. The leaderboard marks this.

The sizes are the files each aligner needs for English, its model and its dictionary, in the version FA-Bench used, without the software around them. They were read from the public downloads on January 1, 2027. Ciada’s models were 21 MB in version 0.1.0 and are 15 MB now. Quebec and ElevenLabs run as services, and NeuFA’s model was not released, so they have no size.

## Unseen languages

The test uses 222 DoReCo field recordings in seven languages, with word times corrected by hand: Beja, Nafsan, Yali, Northern Alta, Yucatec Maya, Light Warlpiri and Nisvai. None was in the training data, and Ciada has no spelling rules for them. Some settings, such as the sound assigned to each letter, were chosen with these recordings in view, so results on a new language may be slightly lower.

| | Within 25 ms | 50 ms | 100 ms |
| --- | ---: | ---: | ---: |
| Ciada, from spelling | 80.7 | 92.5 | 98.0 |
| Ciada, from linguists’ transcriptions | 81.8 | 92.7 | 98.2 |
| Meta MMS | 40.0 | 68.6 | 90.7 |

## Speed

Measured on 162 English recordings from FLEURS, 30 minutes in total, on an Apple M3 Pro laptop. Each command was timed from launch to its last file. MFA was fastest with six processes, shown here, and aligned 160 of the 162. About 31 of its 41 seconds appear to be startup, so on a large collection the gap narrows to roughly double. WhisperX, Meta’s and Qwen’s aligners were timed later on another 162 FLEURS recordings, 26 minutes in total, where Ciada ran at 328×. Each was run as its makers document it, on the CPU, in the fastest of the settings tried. WhisperX used its default English model. All three were made with a GPU in mind. On this laptop’s, Meta’s aligner reached 50×. RTFx is the length of the audio divided by the processing time.

| System | Time for 30 minutes of speech | RTFx | Peak memory of one process |
| --- | ---: | ---: | ---: |
| Ciada, many recordings at once (align_many) | 5.4 s | 334× | 0.6 GB |
| Ciada, one recording at a time | 9.2 s | 197× | 0.5 GB |
| MFA 3.4.5, six processes | 40.6 s | 45× | 1.8 GB |
| WhisperX 3.8.6, its alignment step | 39.9 s for 26 minutes | 39× | 2.1 GB |
| Meta MMS aligner, all cores | 77.7 s for 26 minutes | 20× | 3.2 GB |
| Qwen3-ForcedAligner-0.6B, eight recordings at once | 82.0 s for 26 minutes | 19× | 5.5 GB |

## Method

The score is the share of word starts and ends within 25 ms of the reference. Each language has equal weight in the average.

Both systems received the audio and the plain text. Ciada used its own reading rules. MFA 3.4.5 used its released model and dictionary for each language, and its letter-to-sound model for words missing from the dictionary. Dutch has no such model, so Ciada’s sounds were used for those words. MFA was run with two speaker settings, and the better result is reported. Each word of the reference was given to MFA as one word, without its own splitting of Korean words.

The sets were chosen because none names MFA as the source of its marks. Some were marked by hand from the start. Waxholm, IFA, C-COST and the Seoul Corpus began with a different automatic aligner and were corrected by hand. MARC-Fr was marked by sound, and its word edges are probably derived from those marks. Databaker does not document how its marks were made, but their positions are consistent with manual placement.

Edges within 5 ms of the start or end of a file were excluded for both systems, because many of them reflect the file’s limit. Clips containing a word MFA could not pronounce were also excluded for both.

Some sets are small. Mandarin has one studio speaker, and Dutch and Portuguese have two speakers each. Two of the four Italian speakers have marks that look unreliable, which lowers both systems. Ciada’s Dutch spelling rules were corrected on half of the Dutch recordings. On the other half, Ciada scores 82.0 and MFA 64.2.

WildPhonemes is reported separately because its marks started from MFA and another aligner. On its held-out half, across 11 languages, Ciada scores 81.1 and MFA 76.8. MFA is slightly ahead in Korean, Russian and Thai, within the uncertainty.

Echo removal was tried on meetings recorded by a table microphone. 89.6% of word edges fell within 25 ms of where Ciada puts them on the speaker's own headset recording, against 89.2% without removing the echo.

[Training data](TRAINING-DATA.md) lists the sets that influenced any choices.
