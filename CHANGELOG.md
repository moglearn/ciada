# Changelog

## 0.1.0

First usable release.

- `ciada.align` returns the start and end of each word and sound, with a margin for every edge, in 102 languages from plain text.
- The four models (21 MB) are inside the package. Nothing is downloaded after the install.
- The `ciada` command, with output as SRT, WebVTT, Praat TextGrid, JSON, CSV and Audacity labels.
- `align_many` for folders, `check=True` for words that were never said, long recordings, room echo, and numbers as written in 30 languages.
- `Live`, which aligns while the audio arrives (experimental).
- A browser version, `@moglearn/ciada` on npm.
