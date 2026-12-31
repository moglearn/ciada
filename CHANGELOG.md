# Changelog

## Unreleased

- `Live`: the last word is no longer lost when the audio stops as soon as it is said, as with synthetic voices and recordings that are cut closely. A word broken off early is still reported as not said; one that was half said may now count as said.

## 0.3.0

- A smaller package: 12.8 MB to download instead of 18, and 15 MB of models instead of 21. Word times are the same to the millisecond on 200 recordings in ten languages, clean and in noise. The spelling model, which reads names and new words, is now kept in 8 bits: it agrees with its dictionary on 83.62 % of 20,000 words, where it was 83.66 %.
- Recordings with more than about a minute of silence, noise or other speech that the text does not have: words are no longer placed inside that stretch. In our checks with 70 to 420 seconds of it, half of the words next to it could end up there.
- Sentences of the text that were not read get no times, however long the quiet or the other speech in their place lasts, and in short recordings and `Live` too, with or without `check`: `start` and `end` are `None`, `said` is `False`. Before, a skipped sentence could be laid into a pause of ten seconds or more, and `Live` gave its words times in whatever was said next.
- Somebody else talking in place of sentences that were not read: those sentences get no times, and `uncovered` lists the other speech. Before, the two canceled out, and the words were laid over whatever was said there. In three recordings of 16 minutes, put together from everyday recordings with eight such places each, 969 of the 1,025 unread words got a time; now 97 do. In loud noise, and where only a few sentences were read, many are still missed.
- Loud noise is no longer taken for speech that the text does not have, which pushed the words said there to its edges.
- A soft voice next to a long pause is no longer cut away with it.
- Recordings of some minutes in very loud noise: words no longer pile up at one point.
- On a Mac the program could end with a crash at its first alignment, though rarely: two models were loading at once and one took away the memory of the other.
- Right results on Intel servers of 2023 and later (those with AMX) with onnxruntime 1.22 to 1.24, which is what Python 3.10 installs. These versions work out one layer of the speech model wrong there, so some words were misplaced in longer recordings.
- `check=True` finds single words that were not said in recordings of more than 30 seconds too. Before, only whole passages were found there.
- Short recordings of a reader and somebody else, as in an interview: the words next to the other person's talk are placed better. `uncovered` starts and ends where that talk does, 0.13 seconds off on average in our practice recordings, and never overlaps a word.
- One sentence out of a long recording: `uncovered` lists the speech around it. It was empty when there was much more of that than of the text.
- Recordings under 30 seconds in which a sentence of the text is missing, or in which the text is read twice: the words that were said keep their places. Before, only longer recordings were checked for this.
- Seconds of quiet hiss before or after the speech no longer move words or lower their scores. Speech that loud noise hides from the speech model is never taken for such silence.
- Japanese: a number in digits followed later in the sentence by a number word (10時に東京駅で十分) no longer takes the readings of the words between them.
- Short words in capitals for weight ("you AND me", "C'EST FINI", "das IST gut") can be read as words, and not only letter by letter.
- One word typed with different apostrophes (ng'ombe, ng’ombe, ngʼombe) is read the same. So are Persian words with and without a zero-width joint (می‌خواهم), which could not be read before.
- Turkish Instagram and Istanbul, typed with an I, can be read with an i.
- Marks of subtitles in the text (`<i>`, `{\an8}`) are not read aloud.
- A word in another script inside an English text no longer asks for the package `uroman`.
- Subtitles keep punctuation that was given as items of its own, and a sentence still ends where its last word was not read. The command line says how many words a file lacks.
- Letters taken apart into their marks, as in file names on a Mac, read like whole ones. Korean text in this form could not be read before.
- Turkish and Azerbaijani: the capital I is read as ı.
- Punctuation given as items of a word list ("hello", ",", "world") takes no time. Such an item comes back with `said` false.
- Browser package: a stereo recording with one side upside down is no longer silent.
- `Live`: a pause of 15 seconds or more no longer stops the session with an error. A false start, a few words before the text, noise before the first word and talking on after the last one no longer pull words away from where they were said. The usual wait until a word is final went from 0.64 to 0.67 seconds. When the reader leaves out a sentence, the words after it are found again. A prompt of one to three words becomes final in the silence after it, without `finish()`.
- Japanese: numbers with 万, dates, times and percent signs in a passage are read as one piece, English words are read the way Japanese says them, and no word of a list is lost next to a sign.
- Passages in capitals: words are read as words and initials as letters, whichever fits the recording.
- Footnote marks such as [1] right after a word take no time.
- Numbers with an ending (15th in other languages: 15-та, 15वीं), letters mixed with digits (H5N1, 802.11n), dates such as 24.12., web addresses, "miles/h" and amounts next to another number are no longer read only in part.
- English "am" is the word, except after a number. German words with ge-, be- and -chst are read right. Thai text with ํ and า typed apart can be read. Korean words in straight quotes can be read.
- Single Latin letters inside text in another script are read as their names.
- `tightened()` keeps out of speech that the text does not have.
- Command line: audio can be piped in, a missing file or a folder given as output is refused before any work is done, and the same output cannot be given twice.
- Japanese text of more than about 5,000 characters is read. It ended in an error before. A unit after a number (5 mm, 1040 km) stays one word, and the う of 行きましょう is a long o.
- Footnotes after a number or a sign (1990.[4], 50%[12]) take no time. Initials behind an apostrophe (l'URSS, dell'FBI) can be said letter by letter. French centuries in capitals (XVIIIE) are read.
- Turkish and Azerbaijani: initials such as FIFA can have the ı or the i, whichever fits the recording, and India or Internet at the start of a sentence have the i.
- Any apostrophe will do: L´été and L`été are read like L'été.
- Audio can be a pipe or a path taken from a NumPy array. Languages can be given by their own names (Deutsch, español).
- Subtitles break sentences at the marks of Armenian, Ethiopic, Khmer, Burmese and Greek too.

## 0.2.0

- `check=True` also finds speech that is not in the text: "um", a word said twice, a remark. It is listed in `result.extra` with its times, its sounds and its place among the words, and the words beside it are placed better: next to words taken out of the text, 54% of the edges in conversation were within 25 ms instead of 43%, and 73% instead of 64% in read speech. `check=True` takes a little under twice as long as without it. `ciada --check` prints it, and a TextGrid gets an "extra" tier.
- Long recordings that say the same thing more than once are lined up correctly: a chapter read twice, a file that loops, drills. Before, an hour played three times had 63% of its words more than a second off, and 24 minutes read by two people one after the other were mostly marked as not said. This by itself changes nothing for other recordings.
- A word's start and end go where most of the likelihood lies within 40 ms, not 20. Far misses get rarer, at a small cost in the finest measure: over ten languages 93.8% of the edges are within 50 ms instead of 93.6%, 82.0% within 25 ms as before, and 76.7% within 20 ms instead of 76.9%.
- `tightened()` takes `start` and `closure`, for corpora such as Buckeye that count the silent closure of a p, b, t, d, k or g after a pause as part of the word.

## 0.1.2

- Faster everywhere. On an Apple M3 Pro, 162 English recordings take 5.4 seconds with `align_many` instead of 7.5, and 9.2 instead of 11.0 one after another. Those times include starting up. An hour of audio in one file takes 20 seconds.
- Less memory. Many recordings at once need about half of what they did, and echo removal needs a ninth.
- `align_many` and `align_each` work on one recording per core by default, at most 16, and on one at a time on a machine with two cores. `workers` is now the number of recordings at a time. Up to four of them share a process and its models.
- In `align_each` a long recording no longer holds up the ones behind it. The results still come in order.
- Word times are the same as in 0.1.1 on a Mac. On Linux they moved by 0.08 ms on average and 3.7 ms at most in our check.
- The letter model file has new inputs, so the models of 0.1.2 do not work with an older Ciada.

## 0.1.1

- A word beside laughter, a door or another noise no longer spreads over it. On practice clips of conversation, words next to a laugh that were off by more than 0.2 seconds went from 17% to 9%, and words said while laughing from 40% to 20%.
- An hour of audio needs 1.4 GB of memory. It was 5.8 GB.
- `align_each` aligns any number of recordings and hands back each result as soon as it is ready. When a process dies, `align_each` and `align_many` start it again and only the file to blame fails. Before, every file still waiting failed with it. On Python 3.10 and early 3.11 the program could also wait forever after that.
- Reading a long English script needs far less memory and half the time.
- Prices and measures such as "$80.13 km", "$1.25 million" and "R$ 50" are read. Some of them stopped the program before.
- `Live` no longer runs ahead of the speaker for the rest of a recording after one word taken too early.
- The Japanese kana フュ is read.
- `sounds=` with something other than one list per word is refused with a message, and so is the name of a text file that does not exist.
- In a browser, work that is waiting when `close()` is called is refused instead of never ending, and "zh-CN" works like "zh".
- The package carries its type hints (`py.typed`).
- ONNX Runtime's usage reports to Microsoft are switched off. Its own builds send them unless told not to.
- Common words are read better in Catalan, Dutch, Filipino, French, German, Italian, Norwegian and Swedish: "och", "ng", "c'è", "perquè", "mogelijk", "football". English reads "café" as "cafe".
- More ways of writing numbers are read: "$5M", "2½", "10²", "Dec. 24", "1 234,56", "R$ 5 milhões", ordinals such as "1º", and phone numbers in Chinese and Korean.
- Chinese and Japanese words keep the punctuation written against them, so subtitles break at the ends of sentences. Short Japanese sentences are cut into words like long ones, and Thai ๆ repeats the word before it.
- Marks inside a word, as in “영향”을 or 깁슨(Gibson)은, no longer stop it being read.
- `result.warning` catches a wrong text of a few words far more often. Silence in the recording no longer counts in its favor. It is also set when less than half of the text was found. `result.fit` changes a little with this.
- A passage nobody read at the start or end of a long recording is found, and a text far longer than the recording is refused instead of filling the memory.
- `pip install "ciada[ja]"` works without a compiler, on Windows too.
- The command writes UTF-8 when its output goes to a pipe or a file, refuses to write over the file it reads, and says so before the work when an output cannot be written.
- One broken sample no longer spoils a live session, and `Live(delay=0)` waits for words to be said.
- `align_each` hands back the recordings it has taken before it passes on an error of the caller's own list.
- The npm package works with bundlers.

## 0.1.0

First usable release.

- `ciada.align` returns the start and end of each word and sound, with a margin for every edge, in 102 languages from plain text.
- The four models (21 MB) are inside the package. Nothing is downloaded after the install.
- The `ciada` command, with output as SRT, WebVTT, Praat TextGrid, JSON, CSV and Audacity labels.
- `align_many` for folders, `check=True` for words that were never said, long recordings, room echo, and numbers as written in 30 languages.
- `Live`, which aligns while the audio arrives (experimental).
- A browser version, `@moglearn/ciada` on npm.
