"""The surface forms a model knows, and the candidate casings of each word."""

import itertools
from collections.abc import Iterable, Iterator, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from casewise import casing, constants, models

_UNKNOWN_IDS: Mapping[casing.CasingClass, int] = {
    casing.CasingClass.LOWER: constants.UNKNOWN_LOWER_ID,
    casing.CasingClass.TITLE: constants.UNKNOWN_TITLE_ID,
    casing.CasingClass.UPPER: constants.UNKNOWN_UPPER_ID,
    casing.CasingClass.MIXED: constants.UNKNOWN_MIXED_ID,
    casing.CasingClass.CASELESS: constants.UNKNOWN_CASELESS_ID,
}


def sort_words(word_counts: Mapping[str, int]) -> list[str]:
    """Order surface forms for a vocabulary.

    The casings of a word end up next to each other, most frequent first.
    `find_candidates` depends on this order.

    Args:
        word_counts: How often each surface form occurs.

    Returns:
        The surface forms, sorted by lookup key and then by falling count.
    """
    return sorted(word_counts, key=lambda word: (casing.lookup_key(word), -word_counts[word], word))


def index_words(words: Sequence[str]) -> dict[str, int]:
    """Map each surface form of a sorted vocabulary to its word ID.

    Args:
        words: Vocabulary in the order given by `sort_words`.

    Returns:
        The word IDs, which start after those of the groups of unknown words.
    """
    return dict(zip(words, itertools.count(constants.FIRST_WORD_ID), strict=False))


def find_word_id(token: str, word_ids: Mapping[str, int]) -> int:
    """Return the ID of a token, or of the group it belongs to if it is unknown.

    Args:
        token: The surface form to look up.
        word_ids: Word IDs made by `index_words`.

    Returns:
        The ID of the word, of the numbers, or of the unknown words with this casing.
    """
    word_id = word_ids.get(token)
    if word_id is not None:
        return word_id
    if token.isnumeric():
        return constants.NUMBER_ID
    return _UNKNOWN_IDS[casing.classify(token)]


def find_candidates(
    words: Sequence[str], word_frequencies: npt.NDArray[np.float32], config: models.TrainingConfig
) -> dict[str, tuple[int, ...]]:
    """Return the word IDs of the casings to consider for each lookup key.

    Args:
        words: Vocabulary in the order given by `sort_words`.
        word_frequencies: Relative frequency by word ID, including group IDs.
        config: Settings that limit the number of candidates.

    Returns:
        The word IDs by lookup key, most frequent casing first.
    """
    candidates: dict[str, tuple[int, ...]] = {}
    for key, word_ids in _group_by_key(words):
        if len(word_ids) == 1:
            candidates[key] = tuple(word_ids)
            continue
        frequencies = word_frequencies[word_ids]
        ranking = np.argsort(-frequencies, kind="stable")[: config.max_candidates]
        threshold = config.min_candidate_share * frequencies.sum()
        candidates[key] = tuple(word_ids[rank] for rank in ranking.tolist() if frequencies[rank] >= threshold)
    return candidates


def choose_rare_words(word_counts: Mapping[str, int], words: Iterable[str], config: models.TrainingConfig) -> list[str]:
    """Return the surface forms to remember without learning their contexts.

    A word that has a casing in the vocabulary is left out, because the few times it
    was written differently are more likely to be errors.

    Args:
        word_counts: Counts of all surface forms, including those of the vocabulary.
        words: The vocabulary.
        config: Settings that limit the number of candidates.

    Returns:
        The casings of a word next to each other, most frequent first.
    """
    known_keys = {casing.lookup_key(word) for word in words}
    rare_words = sort_words(
        {
            word: count
            for word, count in word_counts.items()
            if casing.lookup_key(word) not in known_keys and casing.classify(word) is not casing.CasingClass.CASELESS
        }
    )
    frequencies = np.zeros(len(rare_words) + constants.FIRST_WORD_ID, dtype=np.float32)
    frequencies[constants.FIRST_WORD_ID :] = [word_counts[word] for word in rare_words]
    candidates = find_candidates(rare_words, frequencies, config)
    return [rare_words[word_id - constants.FIRST_WORD_ID] for word_ids in candidates.values() for word_id in word_ids]


def _group_by_key(words: Sequence[str]) -> Iterator[tuple[str, list[int]]]:
    numbered = enumerate(words, start=constants.FIRST_WORD_ID)
    for key, group in itertools.groupby(numbered, key=lambda item: casing.lookup_key(item[1])):
        yield key, [word_id for word_id, _ in group]
