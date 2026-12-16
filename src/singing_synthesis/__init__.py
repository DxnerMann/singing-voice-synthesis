"""Singing voice synthesis from a lyric and a score.

``synthesize`` is the speech method. ``synthesize_phoneme`` is the phoneme method.
"""

from singing_synthesis.phoneme import synthesize as synthesize_phoneme
from singing_synthesis.pipeline import synthesize

__all__ = ["synthesize", "synthesize_phoneme"]
