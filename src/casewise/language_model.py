"""N-gram storage and probability lookup."""

import dataclasses
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from casewise import constants

WordIds: TypeAlias = npt.NDArray[np.int64]
NgramKeys: TypeAlias = npt.NDArray[np.uint64]
Frequencies: TypeAlias = npt.NDArray[np.float32]


def pack_ngrams(*columns: WordIds) -> NgramKeys:
    """Combine up to three word IDs per n-gram into one sortable integer.

    Args:
        *columns: One array per position, from the first word to the last.

    Returns:
        One key per n-gram. Keys sort by the first word, then by the following ones.
    """
    keys = np.zeros(columns[0].shape, dtype=np.uint64)
    for column in columns:
        keys = (keys << np.uint64(constants.WORD_ID_BITS)) | column.astype(np.uint64)
    return keys


@dataclasses.dataclass(frozen=True, eq=False)
class NgramTable:
    """A number for each of many n-grams.

    This is usually the frequency of the last word, given the words before it.

    Attributes:
        keys: Packed n-grams in ascending order.
        frequencies: The number for each n-gram.
    """

    keys: NgramKeys
    frequencies: Frequencies

    def look_up(self, keys: NgramKeys, *, missing: float = 0) -> Frequencies:
        """Return the number for each n-gram, or ``missing`` if there is none.

        Args:
            keys: N-grams packed by `pack_ngrams`.
            missing: Number to return for n-grams that are not in the table.

        Returns:
            The numbers in the order of the keys.
        """
        if not len(self.keys):
            return np.full(keys.shape, missing, dtype=np.float32)
        positions = np.searchsorted(self.keys, keys)
        positions[positions == len(self.keys)] = 0
        is_found = self.keys[positions] == keys
        return np.where(is_found, self.frequencies[positions], np.float32(missing))


@dataclasses.dataclass(frozen=True, eq=False)
class LanguageModel:
    """Interpolated n-gram model over surface forms.

    Attributes:
        weights: Interpolation weights for each number of known context words,
            starting with none. Each row goes from the unigram to the longest n-gram
            that fits.
        uniform_weight: Weight of the uniform distribution over the vocabulary.
        word_frequencies: Relative frequency by word ID.
        ngram_tables: Tables for bigrams and trigrams, as far as the order goes.
    """

    weights: tuple[tuple[float, ...], ...]
    uniform_weight: float
    word_frequencies: Frequencies
    ngram_tables: tuple[NgramTable, ...]

    @property
    def order(self) -> int:
        """Length of the longest n-gram used."""
        return len(self.weights)

    def score(self, before_previous: WordIds, previous: WordIds, current: WordIds) -> npt.NDArray[np.float64]:
        """Return the log probability of each current word in its context.

        Context words may be `constants.NO_WORD_ID`, at the start of a sentence. The
        weights for the remaining context are then used.

        Args:
            before_previous: IDs of the words two positions before the current ones.
            previous: IDs of the words just before the current ones.
            current: IDs of the words to score.

        Returns:
            The natural logarithm of each probability, in the order of ``current``.
        """
        weights = np.zeros((self.order, self.order))
        for row, row_weights in enumerate(self.weights):
            weights[row, : len(row_weights)] = row_weights
        context = (previous, before_previous)[: self.order - 1]
        is_present = [column != constants.NO_WORD_ID for column in context]
        context_sizes = np.sum(is_present, axis=0, dtype=np.int64, initial=0)
        query_weights = weights[np.broadcast_to(context_sizes, current.shape)]

        uniform = self.uniform_weight / len(self.word_frequencies)
        probabilities = uniform + query_weights[:, 0] * self.word_frequencies[current]
        for size, table in enumerate(self.ngram_tables, start=1):
            rows = np.flatnonzero(context_sizes >= size)
            columns = [column[rows] for column in (*context[:size][::-1], current)]
            frequencies = table.look_up(pack_ngrams(*columns))
            probabilities[rows] += query_weights[rows, size] * frequencies
        return np.log(probabilities)


@dataclasses.dataclass(frozen=True, eq=False)
class KneserNeyModel:
    """N-gram model over surface forms with modified Kneser-Ney smoothing.

    The discount taken from n-grams that were seen decides how much the next shorter
    n-gram counts, separately for each context.

    Attributes:
        uniform_weight: Weight of the uniform distribution over the vocabulary.
        word_frequencies: Probability by word ID, from the number of different words
            found before it.
        ngram_tables: Discounted frequencies for bigrams and trigrams, as far as the
            order goes.
        backoff_tables: For the same lengths, the weight of the next shorter n-gram by
            context.
    """

    uniform_weight: float
    word_frequencies: Frequencies
    ngram_tables: tuple[NgramTable, ...]
    backoff_tables: tuple[NgramTable, ...]

    def score(self, before_previous: WordIds, previous: WordIds, current: WordIds) -> npt.NDArray[np.float64]:
        """Return the log probability of each current word in its context.

        Context words may be `constants.NO_WORD_ID`, at the start of a sentence. Only
        the n-grams that fit are then used.

        Args:
            before_previous: IDs of the words two positions before the current ones.
            previous: IDs of the words just before the current ones.
            current: IDs of the words to score.

        Returns:
            The natural logarithm of each probability, in the order of ``current``.
        """
        uniform = self.uniform_weight / len(self.word_frequencies)
        probabilities = uniform + (1 - self.uniform_weight) * self.word_frequencies[current]
        is_complete = np.ones(current.shape, dtype=np.bool_)
        context: tuple[WordIds, ...] = ()
        for word_ids, ngrams, backoffs in zip(
            (previous, before_previous), self.ngram_tables, self.backoff_tables, strict=False
        ):
            context = (word_ids, *context)
            is_complete &= word_ids != constants.NO_WORD_ID
            rows = np.flatnonzero(is_complete)
            columns = [column[rows] for column in context]
            weights = backoffs.look_up(pack_ngrams(*columns), missing=1)
            frequencies = ngrams.look_up(pack_ngrams(*columns, current[rows]))
            probabilities[rows] = frequencies + weights * probabilities[rows]
        return np.log(probabilities)
