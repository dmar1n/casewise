"""Casing classes, lookup keys and generation of cased forms.

Nothing here depends on the language. Conventions such as Dutch ``IJsland`` or
Irish ``hÉireann`` are learned from the vocabulary as capital patterns.
"""

import collections
import enum
import functools
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Final, TypeAlias

# A few words make up most of any text, so remembering them avoids most of the work.
_REMEMBERED_WORDS: Final = 1 << 16

CapitalPattern: TypeAlias = tuple[bool, ...]
"""Which of the first letters of a capitalised word are upper case."""


class CasingClass(enum.StrEnum):
    """How the letters of a word are cased.

    Attributes:
        LOWER: Every cased letter is lower case.
        TITLE: Only the first cased letter is upper case, including single letters.
        UPPER: Two or more cased letters, all upper case.
        MIXED: Any other combination, such as ``iPhone``.
        CASELESS: There are no cased letters, as in numbers or Chinese.
    """

    LOWER = "lower"
    TITLE = "title"
    UPPER = "upper"
    MIXED = "mixed"
    CASELESS = "caseless"


def normalize(text: str) -> str:
    """Return the NFC form, so equal-looking words compare equal.

    Args:
        text: Text in any Unicode normalisation form.

    Returns:
        The text with characters composed where possible.
    """
    return unicodedata.normalize("NFC", text)


@functools.lru_cache(maxsize=_REMEMBERED_WORDS)
def lookup_key(word: str) -> str:
    """Return the form shared by all casings of a word.

    Uses lower case rather than case folding, which would merge different words
    such as German ``Maße`` and ``Masse``.

    Args:
        word: A word in any casing.

    Returns:
        The normalised lower-case form.

    Examples:
        >>> lookup_key("McDonald") == lookup_key("MCDONALD")
        True
    """
    return normalize(normalize(word).lower())


@functools.lru_cache(maxsize=_REMEMBERED_WORDS)
def classify(word: str) -> CasingClass:
    """Return the casing class of a word.

    Args:
        word: The word to classify. Letters without case are ignored.

    Returns:
        The class that describes all cased letters of the word.

    Examples:
        >>> [str(classify(word)) for word in ("the", "The", "THE", "iPhone", "42")]
        ['lower', 'title', 'upper', 'mixed', 'caseless']
    """
    flags = [_is_upper(letter) for letter in word if _is_cased(letter)]
    if not flags:
        return CasingClass.CASELESS
    if not any(flags):
        return CasingClass.LOWER
    if flags[0] and not any(flags[1:]):
        return CasingClass.TITLE
    return CasingClass.UPPER if all(flags) else CasingClass.MIXED


def to_upper(key: str) -> str | None:
    """Return the upper-case form, or None if it would change the letters.

    Args:
        key: The lookup key of the word.

    Returns:
        The upper-case form, or None if its lookup key would be a different one.
    """
    return _if_same_word(key.upper(), key)


def to_capitalized(key: str, patterns: Mapping[str, CapitalPattern]) -> str | None:
    """Return a word as it is written when capitalised, for example as a name.

    Args:
        key: The lookup key of the word.
        patterns: Exceptions learned by `learn_capital_patterns`.

    Returns:
        The capitalised form, or None if the word does not start with a cased letter
        or if capitalising it would change its letters.

    Examples:
        >>> to_capitalized("ijsland", {"ij": (True, True)})
        'IJsland'
        >>> to_capitalized("ijsland", {})
        'Ijsland'
    """
    if not key or not _is_cased(key[0]):
        return None
    return _apply_pattern(key, _find_pattern(key, patterns))


def capitalize_sentence_start(word: str, patterns: Mapping[str, CapitalPattern]) -> str:
    """Return a lower-case word with the capital that starts a sentence.

    Words that already contain a capital are returned unchanged. Patterns that keep
    the first letter lower case mark names, so they do not apply here: Irish
    ``bhfuil`` becomes ``Bhfuil``.

    Args:
        word: The first word of a sentence.
        patterns: Exceptions learned by `learn_capital_patterns`.

    Returns:
        The capitalised word, or the same word if it cannot be capitalised.
    """
    if classify(word) is not CasingClass.LOWER or not _is_cased(word[0]):
        return word
    pattern = _find_pattern(word, patterns)
    return _apply_pattern(word, pattern if pattern[0] else (True,)) or word


def learn_capital_patterns(
    words: Iterable[str], *, min_words: int, min_share: float, max_prefix: int
) -> dict[str, CapitalPattern]:
    """Learn how capitalised words are written, from their first letters.

    Args:
        words: Distinct surface forms from the vocabulary.
        min_words: How many capitalised words must share a prefix before it is trusted.
        min_share: Share of those words that must follow the same pattern.
        max_prefix: Length of the longest prefix to consider.

    Returns:
        Patterns by lower-case prefix. Only prefixes that differ from what a shorter
        prefix already implies are included.
    """
    pattern_counts: dict[str, collections.Counter[CapitalPattern]] = collections.defaultdict(collections.Counter)
    for word in words:
        if classify(word) not in (CasingClass.TITLE, CasingClass.MIXED):
            continue
        key = lookup_key(word)
        flags = tuple(_is_upper(letter) for letter in word)
        if len(key) != len(word):
            continue
        for length in range(1, min(len(word), max_prefix) + 1):
            # A capital after the prefix means the prefix cannot explain the word;
            # the empty pattern counts it as evidence against every other one.
            pattern = () if any(flags[length:]) else flags[:length]
            pattern_counts[key[:length]][pattern] += 1

    patterns: dict[str, CapitalPattern] = {}
    for prefix in sorted(pattern_counts, key=len):
        counts = pattern_counts[prefix]
        pattern, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
        total = counts.total()
        is_reliable = total >= min_words and count >= min_share * total
        inherited = _find_pattern(prefix, patterns)
        inherited += (False,) * (len(prefix) - len(inherited))
        if pattern and is_reliable and pattern != inherited:
            patterns[prefix] = pattern
    return patterns


def _is_upper(letter: str) -> bool:
    return letter != letter.lower()


def _is_cased(letter: str) -> bool:
    return _is_upper(letter) or letter != letter.upper()


def _find_pattern(key: str, patterns: Mapping[str, CapitalPattern]) -> CapitalPattern:
    for length in range(len(key), 0, -1):
        pattern = patterns.get(key[:length])
        if pattern is not None:
            return pattern
    return (True,)


def _apply_pattern(key: str, pattern: CapitalPattern) -> str | None:
    # str.title() handles letters with a separate title-case form, such as Croatian ǆ.
    first = key[0].title() if pattern[0] else key[0]
    rest = "".join(
        letter.upper() if is_upper else letter for letter, is_upper in zip(key[1:], pattern[1:], strict=False)
    )
    return _if_same_word(first + rest + key[len(pattern) :], key)


def _if_same_word(form: str, key: str) -> str | None:
    normalized = normalize(form)
    return normalized if lookup_key(normalized) == key else None
