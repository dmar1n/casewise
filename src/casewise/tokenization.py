"""Splitting a line into tokens without losing its spacing."""

from collections.abc import Iterable
from typing import Final, Protocol

import regex

_TOKEN: Final = regex.compile(r"[\p{L}\p{M}\p{N}]+|\S")


class Tokenizer(Protocol):
    """Finds the tokens of a line.

    Implementations must be picklable, because training runs in several processes.
    """

    @property
    def name(self) -> str:
        """Identifier saved with a model to detect a mismatched tokenizer."""
        ...

    def find_spans(self, text: str) -> Iterable[tuple[int, int]]:
        """Return the start and end of each token, in order and without overlaps.

        Args:
            text: One line of text.

        Returns:
            The offsets of each token in the text. The end is not part of the token.
        """
        ...


class UnicodeTokenizer:
    """Default tokenizer, for any language that separates words.

    Runs of letters, marks and digits form one token. Any other character except
    white space is a token by itself, so ``l'Italia`` gives ``l``, ``'``, ``Italia``.
    """

    @property
    def name(self) -> str:
        """Identifier saved with a model to detect a mismatched tokenizer."""
        return "unicode-v1"

    def find_spans(self, text: str) -> Iterable[tuple[int, int]]:
        """Return the start and end of each token, in order and without overlaps.

        Args:
            text: One line of text.

        Returns:
            The offsets of each token in the text. The end is not part of the token.
        """
        return [match.span() for match in _TOKEN.finditer(text)]


def replace_tokens(text: str, spans: Iterable[tuple[int, int]], replacements: Iterable[str]) -> str:
    """Return the text with every token replaced and its spacing unchanged.

    Args:
        text: The original text.
        spans: Start and end of each token, in order and without overlaps.
        replacements: The new text of each token.

    Returns:
        The new text.
    """
    pieces: list[str] = []
    position = 0
    for (start, end), replacement in zip(spans, replacements, strict=True):
        pieces += (text[position:start], replacement)
        position = end
    return "".join((*pieces, text[position:]))
