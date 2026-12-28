"""Counting words and n-grams within one block of text."""

import collections
import dataclasses
from collections.abc import Mapping
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from casewise import constants, corpus, language_model, tokenization, vocabulary

NgramCounts: TypeAlias = tuple[language_model.NgramKeys, npt.NDArray[np.int64]]


@dataclasses.dataclass(frozen=True, kw_only=True)
class TextSummary:
    """Size of one block of text, or of several added together.

    Attributes:
        lines: Lines that are not blank.
        words: Words, without numbers and punctuation.
        learned_words: Those of `words` whose casing is informative.
    """

    lines: int = 0
    words: int = 0
    learned_words: int = 0

    def __add__(self, other: "TextSummary") -> "TextSummary":
        """Return the size of both texts together.

        Args:
            other: Size of the other text.

        Returns:
            A new summary with the sum of each number.
        """
        return TextSummary(
            lines=self.lines + other.lines,
            words=self.words + other.words,
            learned_words=self.learned_words + other.learned_words,
        )


def count_words(block: bytes, tokenizer: tokenization.Tokenizer) -> tuple[collections.Counter[str], TextSummary]:
    """Count the informative surface forms of a block, leaving out numbers.

    Args:
        block: UTF-8 text made of whole lines.
        tokenizer: Divides the lines into tokens.

    Returns:
        The counts, and the size of the whole block to compare them with.
    """
    lines = 0
    all_counts: collections.Counter[str] = collections.Counter()
    counts: collections.Counter[str] = collections.Counter()
    for line in corpus.decode_lines(block):
        if line.strip():
            lines += 1
        tokens = corpus.split_tokens(line, tokenizer)
        all_counts.update(tokens)
        for run in corpus.informative_runs(line, tokens):
            counts.update(run)
    for number in [word for word in counts if word.isnumeric()]:
        del counts[number]
    summary = TextSummary(lines=lines, words=_sum_words(all_counts), learned_words=_sum_words(counts))
    return counts, summary


def count_ngrams(
    block: bytes, tokenizer: tokenization.Tokenizer, word_ids: Mapping[str, int], order: int
) -> list[NgramCounts]:
    """Count the n-grams of a block.

    Args:
        block: Complete lines of UTF-8 text.
        tokenizer: Tokenizer the vocabulary was built with.
        word_ids: Word ID by surface form.
        order: Longest n-gram to count.

    Returns:
        Packed n-grams in ascending order with their counts, for each length from 1.
    """
    known_ids = dict(word_ids)
    sequence: list[int] = []
    for line in corpus.decode_lines(block):
        tokens = corpus.split_tokens(line, tokenizer)
        for run in corpus.informative_runs(line, tokens):
            for token in run:
                word_id = known_ids.get(token)
                if word_id is None:
                    word_id = vocabulary.find_word_id(token, word_ids)
                    known_ids[token] = word_id
                sequence.append(word_id)
            sequence.append(constants.NO_WORD_ID)
    ids = np.array(sequence, dtype=np.int64)
    return [_count_windows(ids, length) for length in range(1, order + 1)]


def _sum_words(counts: Mapping[str, int]) -> int:
    return sum(count for token, count in counts.items() if corpus.is_word(token))


def _count_windows(ids: language_model.WordIds, length: int) -> NgramCounts:
    window_count = max(0, len(ids) - length + 1)
    columns = [ids[start : start + window_count] for start in range(length)]
    is_complete = np.logical_and.reduce([column != constants.NO_WORD_ID for column in columns])
    keys = language_model.pack_ngrams(*(column[is_complete] for column in columns))
    unique_keys, counts = np.unique(keys, return_counts=True)
    return unique_keys, counts.astype(np.int64)
