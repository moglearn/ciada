# Changelog

## Unreleased

- A word beside laughter, a door or another noise no longer spreads over it. On practice clips of conversation, words next to a laugh that were off by more than 0.2 seconds went from 17% to 9%, and words said while laughing from 40% to 20%.
- An hour of audio needs 1.4 GB of memory. It was 5.8 GB.
- `align_each` aligns any number of recordings and hands back each result as soon as it is ready. When a process dies, `align_each` and `align_many` start it again and only the file to blame fails. Before, every file still waiting failed with it.
- Reading a long English script needs far less memory and half the time.
- Prices and measures such as "$80.13 km", "$1.25 million" and "R$ 50" are read. Some of them stopped the program before.
- `Live` no longer runs ahead of the speaker for the rest of a recording after one word taken too early.
- The Japanese kana フュ is read.
- `sounds=` with something other than one list per word is refused with a message, and so is the name of a text file that does not exist.
- In a browser, work that is waiting when `close()` is called is refused instead of never ending, and "zh-CN" works like "zh".
- The package carries its type hints (`py.typed`).

## 0.1.0

First usable release.

- `ciada.align` returns the start and end of each word and sound, with a margin for every edge, in 102 languages from plain text.
- The four models (21 MB) are inside the package. Nothing is downloaded after the install.
- The `ciada` command, with output as SRT, WebVTT, Praat TextGrid, JSON, CSV and Audacity labels.
- `align_many` for folders, `check=True` for words that were never said, long recordings, room echo, and numbers as written in 30 languages.
- `Live`, which aligns while the audio arrives (experimental).
- A browser version, `@moglearn/ciada` on npm.
