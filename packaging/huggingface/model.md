---
license: apache-2.0
library_name: ciada
tags: [forced-alignment, speech, phonetics, word-timestamps, onnx]
language: @CODES@
---

# Ciada

A new forced aligner for general use. Give it a recording and the words that were said, and it returns when each word and each sound starts and ends. 102 languages, 21 MB in all, on a CPU.

```sh
pip install ciada
ciada clip.wav "what was said" en
```

The files here are the ones inside the Python package, so there is nothing to download from this page to use it.

| File | What it does |
| --- | --- |
| `speech.onnx` | Hears which sounds are in the recording. Cut down from ZIPA small (CC BY 4.0). |
| `listen.onnx`, `pairs.onnx` | Place the edge between two sounds. |
| `letters.onnx` | Reads English spelling. Taught from the CMU Pronouncing Dictionary. |

On ten sets of recordings whose word edges were not made with the Montreal Forced Aligner (MFA), Ciada put @CIADA@% of word edges within 25 ms of the reference and MFA @MFA@%. Mandarin, Dutch and Portuguese are measured on one or two speakers each. [How it was measured](https://ciada.dev/benchmarks/)

Ciada does not transcribe. Most of its languages have not been compared with word edges that people placed or corrected. [Which ones have](https://ciada.dev/languages/)

[Code](https://github.com/moglearn/ciada) · [Demo](https://ciada.dev/demo/) · [Docs](https://ciada.dev/docs/)
