# Benchmarks

Ciada against the Montreal Forced Aligner (MFA), the usual tool for this job, on recordings whose word edges were not made with either of them. The numbers are the share of word starts and ends within 25 ms of the reference, in percent.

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

## In noise

570 recordings from the ten sets above, up to 60 per language, with noise mixed in 10 dB under the speaker. “People talking” is four other voices in other languages. “Hiss” is steady pink noise. MFA was run with the settings used above. The figures for clean recordings differ a little from the main table because this is a sample. Ciada was trained with noise of these two kinds added to its recordings. MFA’s released models were used as they are.

| Language | Clean, Ciada | MFA | People talking, Ciada | MFA | Hiss, Ciada | MFA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| German | 86.1 | 74.0 | 84.2 | 70.2 | 85.0 | 69.3 |
| Mandarin | 89.4 | 80.0 | 83.0 | 67.9 | 83.4 | 68.3 |
| French | 85.8 | 81.9 | 80.2 | 57.2 | 82.5 | 43.6 |
| Brazilian Portuguese | 78.4 | 70.8 | 80.1 | 66.5 | 78.9 | 68.1 |
| Swedish | 83.8 | 69.1 | 79.4 | 51.4 | 81.4 | 59.5 |
| Thai | 82.7 | 75.1 | 77.7 | 60.2 | 81.9 | 61.3 |
| English | 77.0 | 68.0 | 75.4 | 54.9 | 75.3 | 51.1 |
| Dutch | 81.0 | 65.1 | 76.0 | 49.6 | 78.1 | 41.2 |
| Korean | 85.1 | 73.6 | 76.2 | 38.1 | 80.4 | 40.1 |
| Italian | 71.1 | 60.4 | 68.3 | 58.0 | 69.1 | 51.7 |
| **Average of 10** | **82.0** | **71.8** | **78.1** | **57.4** | **79.6** | **55.4** |

## Speed

162 English recordings from FLEURS, 30 minutes in all, on an Apple M3 Pro laptop. Each command was timed from launch to its last file. MFA was fastest with six processes, shown here, and it aligned 160 of the 162. A run on half the recordings suggests that about 32 of its 48 seconds go to starting up, so on a large collection the gap narrows to roughly double.

| System | Time for 30 minutes of speech | Times real time | Peak memory of one process |
| --- | ---: | ---: | ---: |
| Ciada, align_many | 9.0 s | 200× | 0.7 GB |
| Ciada, one recording at a time | 12.0 s | 151× | 0.8 GB |
| MFA 3.4.5, six processes | 48.2 s | 38× | 1.8 GB |

## How it was measured

The average gives each language the same weight.

Both systems got the audio and the plain words. Ciada read the words with its own rules. MFA 3.4.5 used its released model and dictionary for the language, and its own letter-to-sound model for words the dictionary did not have. Dutch has no such model, so there the missing words got Ciada's sounds. MFA was run with two speaker settings and the better one counts. It got each word of the reference as one word. Its own way of cutting Korean words into smaller parts was not used.

We chose sets that do not name MFA as the source of their marks. Some were marked by hand from the start. Waxholm, IFA, C-COST and the Seoul Corpus began with a different automatic aligner and were corrected by hand. MARC-Fr was marked by sound, and its word edges are probably derived from those. The maker of Databaker does not say how its marks were made, but their positions fit manual placement.

Edges marked within 5 ms of the start or end of a file are left out for both systems, because many of those are the file's limit. Clips with a word MFA could not pronounce are left out for both.

Mandarin is one speaker in a studio, and Dutch and Portuguese have two speakers each. The Dutch spelling rules were corrected on half of the IFA recordings. On the other half Ciada gets 82.0 and MFA 64.2. The marks of two of the four Italian speakers look unreliable, which lowers both systems. [Training data](TRAINING-DATA.md) says which of these sets played a part in choices.
