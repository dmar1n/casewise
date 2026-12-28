"""A tokenizer that keeps words with an apostrophe in one piece."""

import re
from collections.abc import Iterable


class ApostropheTokenizer:
    """Treats ``didn't`` and ``O'Brien`` as single words."""

    _TOKEN = re.compile(r"\w+(?:['\u2019]\w+)*|\S")

    @property
    def name(self) -> str:
        """Identifier saved with the model."""
        return "apostrophe-v1"

    def find_spans(self, text: str) -> Iterable[tuple[int, int]]:
        """Return the start and end of each token.

        Args:
            text: One line of text.

        Returns:
            The offsets of each token in the text. The end is not part of the token.
        """
        return [match.span() for match in self._TOKEN.finditer(text)]
