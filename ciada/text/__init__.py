"""Text side of the aligner: turning written words into sounds without a pronunciation dictionary.

Its pieces, each usable on its own:

- script readers (`arabic`, `cantonese`, `french`, `greek`, `japanese`, `korean`, `mandarin`,
  `russian`, `spanish`, `tamil`, `thai`, `vietnamese`): letters, romanization or kana to sounds, by table and rule;
- `simple`: one small table each for the other languages, and a reader for any script at all;
- `numbers.readings`: numbers, dates, prices, units, initials and short forms in words, every way
  they are said, and `choose.settle`: the recording picks the way;
- `choose.insert_vowels`: where a script leaves vowels out, the recording picks them;
- `arabic_words.by_ear`: the same for Arabic, with its word endings, its article and a table of common words;
- `choose.prefer`: where a word has another way of being said (`OTHER_WAYS`), the recording
  picks it when it clearly has it;
- `choose.fill_unreadable`: a token no reader handles (a sign, another script) takes
  the sounds heard between its readable neighbors.

Sounds are IPA strings. The functions in `choose` work on the speech model's frame-level log
probabilities and never load a model themselves.
"""

from .arabic import read_arabic_script
from .cantonese import read_jyutping
from .choose import ctc_log_prob, fill_unreadable, heard_units, insert_vowels, prefer, settle, share_silent
from .french import french_ways, read_french
from .greek import read_greek
from . import numbers, simple
from .japanese import read_kana
from .korean import read_hangul
from .mandarin import read_pinyin
from .reader import LANGUAGES, sounds_for
from .russian import read_russian
from .spanish import read_spanish
from .tamil import read_tamil
from .thai import read_thai
from .vietnamese import read_vietnamese

# language -> function from the words and their usual sounds to {word index: other ways to say it}
OTHER_WAYS = {"fr": french_ways}

__all__ = [
    "LANGUAGES",
    "sounds_for",
    "read_arabic_script",
    "read_jyutping",
    "read_pinyin",
    "read_kana",
    "read_hangul",
    "read_thai",
    "read_vietnamese",
    "read_french",
    "read_greek",
    "read_tamil",
    "read_russian",
    "read_spanish",
    "ctc_log_prob",
    "heard_units",
    "insert_vowels",
    "fill_unreadable",
    "OTHER_WAYS",
    "prefer",
    "settle",
    "share_silent",
    "numbers",
    "simple",
]
