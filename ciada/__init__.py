"""Ciada: a forced aligner. Give it a recording and what was said; it returns when each word and each sound starts and ends."""

from .aligner import Alignment, Sound, Word, align, languages
from .live import Live
from .many import align_each, align_many

__version__ = "0.1.1"
__all__ = ["align", "align_each", "align_many", "languages", "Live", "Alignment", "Word", "Sound", "__version__"]
