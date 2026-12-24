"""Counting words and n-grams within one block of text."""

import collections
from collections.abc import Mapping
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from casewise import constants, corpus, language_model, tokenization, vocabulary

NgramCounts: TypeAlias = tuple[language_model.NgramKeys, npt.NDArray[np.int64]]


def count_words(
    block: bytes, tokenizer: tokenization.Tokenizer
) -> collections.Counter[str]:
    """Count the surface forms of a block, leaving out numbers."""
    counts: collections.Counter[str] = collections.Counter()
    for line in corpus.decode_lines(block):
        for run in corpus.informative_runs(line, tokenizer):
            counts.update(run)
    for number in [word for word in counts if word.isnumeric()]:
        del counts[number]
    return counts


def count_ngrams(
    block: bytes,
    tokenizer: tokenization.Tokenizer,
    word_ids: Mapping[str, int],
    order: int,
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
        for run in corpus.informative_runs(line, tokenizer):
            for token in run:
                word_id = known_ids.get(token)
                if word_id is None:
                    word_id = vocabulary.find_word_id(token, word_ids)
                    known_ids[token] = word_id
                sequence.append(word_id)
            sequence.append(constants.NO_WORD_ID)
    ids = np.array(sequence, dtype=np.int64)
    return [_count_windows(ids, length) for length in range(1, order + 1)]


def _count_windows(ids: language_model.WordIds, length: int) -> NgramCounts:
    window_count = max(0, len(ids) - length + 1)
    columns = [ids[start : start + window_count] for start in range(length)]
    is_complete = np.logical_and.reduce(
        [column != constants.NO_WORD_ID for column in columns]
    )
    keys = language_model.pack_ngrams(*(column[is_complete] for column in columns))
    unique_keys, counts = np.unique(keys, return_counts=True)
    return unique_keys, counts.astype(np.int64)
