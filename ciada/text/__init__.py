"""Text side of the aligner: turning written words into sounds without a pronunciation dictionary.

Three pieces, each usable on its own:

- script readers (`arabic`, `cantonese`, `french`, `greek`, `japanese`, `korean`, `mandarin`,
  `russian`, `spanish`, `tamil`, `thai`, `vietnamese`): letters, romanization or kana to sounds, by table and rule;
- `choose.insert_vowels`: where a script leaves vowels out, the recording picks them;
- `choose.fill_unreadable`: a token no reader handles (digits, symbols, another script) takes
  the sounds heard between its readable neighbours.

Sounds are IPA strings. The functions in `choose` work on the speech model's frame-level log
probabilities and never load a model themselves.
"""

from .arabic import read_arabic_script
from .cantonese import read_jyutping
from .choose import ctc_log_prob, fill_unreadable, heard_units, insert_vowels
from .french import read_french
from .greek import read_greek
from . import simple
from .japanese import read_kana
from .korean import read_hangul
from .mandarin import read_pinyin
from .reader import LANGUAGES, sounds_for
from .russian import read_russian
from .spanish import read_spanish
from .tamil import read_tamil
from .thai import read_thai
from .vietnamese import read_vietnamese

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
]
