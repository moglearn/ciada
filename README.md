# Ciada

A forced aligner. Give it a recording and what was said, and it returns when each word and each sound starts and ends. One model for many languages, small enough to run on a phone.

It is the timing engine inside [Pronunciada](https://github.com/moglearn/pronunciada) and is being moved here so it can be used alone.

## Status

Not released yet. The aligner is in this repository, but its network files are not published, so `pip install ciada` (0.0.1) still gives an empty package. The first usable release will be 0.1.0. Until then, the same timings are available through `pronunciada.timings`.

## What it will look like

```python
import ciada

result = ciada.align("clip.wav", "¿Dónde está la biblioteca?", "es")
for word in result.words:
    print(word.text, word.start, word.end, word.end_margin)
```

Every word comes back with its start and end in seconds, the sounds inside it, and a margin for each edge: how far off that edge may be. The margins come from recordings with hand-placed edges, where about four real edges in five fell inside them.

Words are read into sounds with no pronunciation dictionary to install or look words up in, in three ways:

- Thirteen languages have a reader written and tuned by hand against recordings with hand-placed word edges: Arabic, Cantonese, French, Greek, Japanese, Korean, Mandarin, Russian, Spanish, Tamil, Thai, Urdu and Vietnamese. Persian, Pashto, Sindhi and Hebrew are read the same way as Arabic and Urdu, with the unwritten vowels picked by the audio, but have not been measured on hand-placed edges. English spelling does not follow rules closely enough, so English is read by a small network that learned its spelling from the CMU Pronouncing Dictionary. It reads words the dictionary never had the same way.
- 84 more languages have a small table each, from Afrikaans to Zulu, including eleven languages in the scripts of India, Amharic, Georgian, Armenian, Lao, Burmese and Khmer. Together with the readers above that is every one of the 102 languages in the FLEURS set. `ciada.languages()` lists every code. These tables were written from the spelling rules. Four of them could be checked against hand-placed word edges (Brazilian Portuguese, Swedish, German, Dutch); the others are untested on real marks.
- Any other language is read letter by letter at the commonest value of each letter, after other scripts are turned into Latin letters (this last step needs `pip install ciada[any]`). Pass the language's two- or three-letter code. On field recordings of 28 languages nobody wrote a reader for, this put 83.5 % of word edges within 25 ms of the hand-corrected ones, against 84.4 % with the linguists' own phonetic transcription. It does badly where spelling is far from sound: on French it scores 77 % where the French reader scores 98 %.

Characters and kanji need a dictionary for their readings, which comes from an optional package: `pip install ciada[zh]`, `ciada[yue]` or `ciada[ja]`. Thai is written without spaces and is cut into words by another optional package, `ciada[th]`. Punctuation written against a word is ignored.

[docs/LANGUAGES.md](docs/LANGUAGES.md) lists every language and how far its reader has been checked.

Numbers, dates, prices, initials and short forms such as "$3.50", "1996" or "km/h" can stay as written. In 30 languages Ciada tries the usual ways of saying them and the recording picks. The time comes back on the token you wrote.

You can always pass the sounds of each word yourself as IPA instead:

```python
ciada.align("clip.wav", "guten Morgen", sounds=[["ɡ", "uː", "t", "ə", "n"], ["m", "ɔ", "ɐ", "ɡ", "ə", "n"]])
```

Three checks are built in:

- `result.warning` is set when the text and the recording do not seem to belong together: the wrong file, the wrong language, or no speech. It is meant for whole texts. One wrong word among several right ones will not set it, and in very echoey rooms it is sometimes set for the right text.
- Echo from a room is found and taken out before alignment. On real meetings recorded by a microphone on the table, 86.9 % of word edges landed within 25 ms of where the speaker's own headset puts them, against 85.9 % without this step. Recordings without echo are normally left as they are. Echoey ones take about a quarter longer. `Live` does not do this.
- `check=True` looks for words in the text that were never said, one at a time or a few in a row. They come back with `said=False` and no times.
- A recording longer than 30 seconds is first lined up roughly against the text. Passages of the text that were never read are marked the same way, and stretches of speech the text does not have are listed in `result.uncovered`. This is also what lets an hour-long recording run in a couple of gigabytes of memory.

For a folder of recordings, `ciada.align_many([(path, text), ...], "es")` runs several at once in separate processes and returns the results in order. On an M3 Pro laptop that is about 270 times real time, against about 140 for one short clip at a time.

Alignment can also run while the audio is still arriving. This part is experimental:

```python
live = ciada.Live("el gato duerme en la cama", "es")
for chunk in microphone:            # 16 kHz samples, any chunk size
    for word in live.feed(chunk):   # words that are now final
        print(word.text, word.start, word.end)
rest = live.finish()
```

A word becomes final about half a second after it was said (`delay=`), and its times do not change afterwards. On short read sentences in fourteen languages, 91.4 % of word edges placed this way were within 25 ms of a hand-placed edge, against 92.9 % when the same clips are aligned whole; on recordings of one to four minutes it was 91.3 %. The networks learned from some of these recordings, so the difference is the figure to read, not the level. Noise before the speaker starts is its weak point: about 1 word in 120 was placed more than 0.2 s off, many of them there. It does not flag words that were never said.

`result.to_textgrid()` gives a Praat TextGrid with a words tier and a sounds tier, and `result.to_dict()` plain data for JSON. From a terminal:

```bash
python -m ciada clip.wav "¿Dónde está la biblioteca?" es --textgrid clip.TextGrid
```

It needs numpy, onnxruntime and soundfile. No PyTorch.

All the model files together are 21 MB.

The any-language reader uses the universal romanizer software 'uroman' written by Ulf Hermjakob, USC Information Sciences Institute (2015-2020), when it is installed. The English reader was taught from the CMU Pronouncing Dictionary, copyright Carnegie Mellon University.

## License

Apache-2.0.
