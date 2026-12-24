# Languages

How Ciada turns text into sounds depends on the language. This page says which way each language is read and how far that reading has been checked. The listening side is one model for every language.

## Readers written by hand and checked against hand-placed word edges (13)

Arabic (`ar`), Cantonese (`yue`), French (`fr`), Greek (`el`), Japanese (`ja`), Korean (`ko`), Mandarin (`zh`), Russian (`ru`), Spanish (`es`), Tamil (`ta`), Thai (`th`), Urdu (`ur`), Vietnamese (`vi`).

Each was tuned on recordings whose word edges were placed by a person, and measured on recordings kept aside. Arabic and Urdu leave short vowels unwritten, so the reader offers the possible vowels and the audio picks.

## Persian, Pashto, Sindhi, Hebrew (4)

Persian (`fa`), Pashto (`ps`), Sindhi (`sd`) and Hebrew (`he`) are read the way Arabic and Urdu are: the letters give the consonants and the long vowels, and the audio picks the short vowels the script leaves out. These four were written from the spelling rules and have not been measured on hand-placed word edges. On the fault check they make the same step up from the any-language reader that the Arabic and Urdu readers do.

## English

English (`en`) is read by a small network that learned English spelling from the CMU Pronouncing Dictionary (about 123,000 words, with the common ones seen more often). No dictionary ships with the package: the network reads any word, and on 1,500 dictionary words it was not shown it gets 93 % of the sounds right. An apostrophe inside a word counts as a letter, so we're and were are read differently. It was measured on hand-placed word edges like the thirteen above.

## Table readers (84)

Afrikaans (`af`), Amharic (`am`), Armenian (`hy`), Assamese (`as`), Asturian (`ast`), Azerbaijani (`az`), Belarusian (`be`), Bengali (`bn`), Bosnian (`bs`), Bulgarian (`bg`), Burmese (`my`), Catalan (`ca`), Cebuano (`ceb`), Chichewa (`ny`), Croatian (`hr`), Czech (`cs`), Danish (`da`), Dutch (`nl`), Estonian (`et`), Filipino (`fil`), Finnish (`fi`), Fula (`ff`), Galician (`gl`), Ganda (`lg`), Georgian (`ka`), German (`de`), Gujarati (`gu`), Hausa (`ha`), Hindi (`hi`), Hungarian (`hu`), Icelandic (`is`), Igbo (`ig`), Indonesian (`id`), Irish (`ga`), Italian (`it`), Javanese (`jv`), Kabuverdianu (`kea`), Kamba (`kam`), Kannada (`kn`), Kazakh (`kk`), Khmer (`km`), Kyrgyz (`ky`), Lao (`lo`), Latvian (`lv`), Lingala (`ln`), Lithuanian (`lt`), Luo (`luo`), Luxembourgish (`lb`), Macedonian (`mk`), Malay (`ms`), Malayalam (`ml`), Maltese (`mt`), Maori (`mi`), Marathi (`mr`), Mongolian (`mn`), Nepali (`ne`), Northern Sotho (`nso`), Norwegian Bokmål (`nb`), Occitan (`oc`), Odia (`or`), Oromo (`om`), Polish (`pl`), Portuguese (`pt`), Punjabi (`pa`), Romanian (`ro`), Serbian (`sr`), Shona (`sn`), Slovak (`sk`), Slovenian (`sl`), Somali (`so`), Sorani Kurdish (`ckb`), Swahili (`sw`), Swedish (`sv`), Tajik (`tg`), Telugu (`te`), Turkish (`tr`), Ukrainian (`uk`), Umbundu (`umb`), Uzbek (`uz`), Welsh (`cy`), Wolof (`wo`), Xhosa (`xh`), Yoruba (`yo`), Zulu (`zu`).

One table of letter-to-sound entries per language, written from the language's spelling rules. Lao and Burmese have small routines of their own: Lao writes five of its vowels before the consonant they follow, and in Burmese a closing consonant is not said but changes the vowel before it. Lao, Burmese and Khmer are written without spaces between words, so each stretch between spaces comes back as one unit; give the words as a list to get a time for each word. Khmer has a routine too: each consonant belongs to one of two series, and the series decides what the vowel sign after it means. Danish and Irish spell far from how they sound, so their tables catch only the regular part; expect less from those two than from the rest. Three were measured on hand-placed word edges after they were written: Brazilian Portuguese, Swedish and German, where the table put 77.0 %, 84.5 % and 86.2 % of word edges within 25 ms, a little ahead of the Epitran rules for the same languages. Dutch was measured later on a hand-segmented corpus: the table was corrected on one half of it and put 82.5 % of word edges within 25 ms on the other half, against 80.1 % for the any-language reader. Italian was run on a set of read sentences from four speakers, with nothing tuned on it: 90 % and 91 % of word edges within 25 ms for two of the speakers and 48 % and 60 % for the other two, the same for the table and the any-language reader, so the spread comes from the marks or the recordings and not from the reading. The others have only been checked for faults against what the speech model hears in read sentences. That check found and fixed faults in Bengali, Assamese, Belarusian and Ukrainian. It is not a measurement of accuracy.

The tables are broad: one sound per letter group, no stress, no vowel reduction. Welsh and Norwegian score poorly on the fault check with every reader we tried, so treat those two with more caution.

## Numbers, dates, prices and short forms

"$3.50", "1996", "10:30", "25 %", "21st", "km/h", "XVIII", "Dr." and "FBI" are not spelled the way they are said, and many can be said in several ways: 2026 is "twenty twenty-six" or "two thousand twenty-six". For 30 languages Ciada writes out the usual ways and the recording picks. The time comes back on the token you wrote; you never see the words.

| | languages |
|---|---|
| Checked on recordings with numbers in them (FLEURS) | English, Spanish, French, German, Italian, Portuguese, Russian, Korean, Mandarin |
| Counting rules only, not checked on recordings | Cantonese, Catalan, Czech, Danish, Dutch, Finnish, Galician, Greek, Hungarian, Indonesian, Malay, Norwegian Bokmål, Polish, Romanian, Swahili, Swedish, Thai, Turkish, Ukrainian, Vietnamese |

Dates, clock times, ordinals, units, money, Roman numerals and initials are covered best in the first row. In the second row expect plain numbers, percentages, prices and the commonest units. Polish and Ukrainian years are read as plain numbers, not as the ordinals people say. Japanese numbers are read by Open JTalk, one way each.

In any other language a number takes whatever sounds were heard in its place, which is a few points less accurate on the number itself. The same goes for a word in a script the reader does not know. A word in Latin letters inside text in another script ("Windows" in Russian or Korean) is read both the English way and by the commonest value of each letter, and the recording picks.

Live alignment cannot wait for the recording, so there each number is read its likeliest way.

## Any other language

Pass its two- or three-letter code. The text is turned into Latin letters if it is in another script (this needs `pip install "ciada[any]"`), and each letter is read at its commonest value across the world's spellings. Text in Arabic or Hebrew script gets its unwritten vowels picked by the audio.

Measured on field recordings of 7 languages that have no reader and were not in the training data, with word times corrected by hand (DoReCo, 222 recordings): 80.2 % of word edges within 25 ms, against 81.0 % with the linguists' own phonetic transcription of the same recordings. The letter values were chosen with these recordings in view.

It does badly where spelling is far from sound. An earlier version that was not told the language scored 76.5 % on French where the French reader scored 98.1 %, and 65.0 % on Arabic where the Arabic reader scored 76.2 %. None of the 102 languages in the FLEURS set is read this way any more; each has a reader of its own.

If you have the sounds of each word, from a dictionary or your own reader, pass them as `sounds=` and none of the above applies.
