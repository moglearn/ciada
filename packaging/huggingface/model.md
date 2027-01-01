---
license: apache-2.0
library_name: ciada
pipeline_tag: automatic-speech-recognition
tags: [forced-alignment, speech, phonetics, word-timestamps, onnx]
language: @CODES@
---

# Ciada

Pretty good forced alignment. Give Ciada a recording and its transcript, and it finds when every word and every sound starts and ends. It covers 1,000+ languages, 102 of them built in, takes 15 MB in all, and runs offline on a CPU.

```sh
pip install ciada
ciada clip.wav "what was said" en
```

| Word edges within 25 ms, average of ten languages | Clean | People talking | Hiss |
| --- | ---: | ---: | ---: |
| **Ciada** | **82.2%** | **77.8%** | **79.4%** |
| Montreal Forced Aligner | 71.8% | 57.4% | 55.4% |
| Meta MMS aligner | 41.1% | 40.0% | 40.4% |

570 recordings, with the noise 10 dB under the speaker. Ciada was trained with these two kinds of noise, and the other aligners were used as released. [How it was measured](https://ciada.dev/benchmarks/)

**#1 on [FA-Bench](https://www.olewave.com/en/leaderboard/fa-bench)**, Olewave's public leaderboard for word timestamps in English, out of 23 systems (December 31, 2026). The board tested version 0.1.0, and newer versions have not been tested there yet. [Scores and a note on tuning](https://github.com/moglearn/ciada/blob/main/docs/BENCHMARKS.md#fa-bench)

The files here are the ones inside the Python package, so there is nothing to download from this page to use it.

| File | What it does |
| --- | --- |
| `speech.onnx` | Hears which sounds are in the recording. Cut down from ZIPA small (CC BY 4.0). |
| `listen.onnx`, `pairs.onnx` | Place the edge between two sounds. |
| `letters.onnx` | Reads English spelling. Taught from the CMU Pronouncing Dictionary. |

Ciada does not transcribe. Most of its languages have not been compared with word edges that people placed or corrected. [Which ones have](https://ciada.dev/languages/)

[Code](https://github.com/moglearn/ciada) · [Demo](https://ciada.dev/demo/) · [Docs](https://ciada.dev/docs/)
