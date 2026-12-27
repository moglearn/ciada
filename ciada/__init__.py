"""Ciada: a forced aligner. Give it a recording and what was said; it returns when each word and each sound starts and ends."""

from .aligner import Alignment, Extra, Sound, Word, align, languages
from .live import Live
from .many import align_each, align_many

__version__ = "0.2.0"
__all__ = ["align", "align_each", "align_many", "languages", "Live", "Alignment", "Word", "Sound", "Extra", "__version__"]
