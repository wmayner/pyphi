# pyright: strict
"""Conversion of a description of a result to text or HTML."""

from unicodedata import combining
from unicodedata import east_asian_width

from pyphi.display.description import Description


def text_width(text: str) -> int:
    """Return how many columns a line of text takes in a terminal."""
    if text.isascii():
        return len(text)
    return sum(
        0 if combining(char) else 2 if east_asian_width(char) in "WF" else 1
        for char in text
    )


def label_width(description: Description) -> int:
    """Return the width of the longest row label in a description.

    The values in all sections are aligned to it.
    """
    labels = (row.label for section in description.sections for row in section.rows)
    return max(map(text_width, labels), default=0)
