"""Choosing the most probable casing of whole sentences."""

import itertools
from collections.abc import Iterator, Sequence
from typing import Protocol, TypeAlias

import numpy as np
import numpy.typing as npt

from casewise import constants, language_model

Lattice: TypeAlias = Sequence[tuple[int, ...]]
"""The candidate word IDs at each position of a sentence."""

_NO_CONTEXT = (constants.NO_WORD_ID,)


class ProbabilityModel(Protocol):
    """Tells how likely words are after the two words before them."""

    def score(
        self, before_previous: language_model.WordIds, previous: language_model.WordIds, current: language_model.WordIds
    ) -> npt.NDArray[np.float64]:
        """Return the log probability of each current word in its context.

        Args:
            before_previous: IDs of the words two positions before the current ones.
            previous: IDs of the words just before the current ones.
            current: IDs of the words to score.

        Returns:
            The natural logarithm of each probability, in the order of ``current``.
        """
        ...


def decode(lattices: Sequence[Lattice], model: ProbabilityModel) -> list[list[int]]:
    """Find the best candidate at every position of every sentence.

    Sentences are decoded independently, but share one probability lookup because
    many small lookups are much slower than a large one.

    Args:
        lattices: The candidates at each position, for each sentence.
        model: Gives the probability of a candidate in its context.

    Returns:
        For each sentence, the index of the chosen candidate at each position. Equal
        scores favour the candidate listed first.
    """
    queries: list[tuple[int, int, int]] = []
    for lattice in lattices:
        for window in _windows(lattice):
            if _is_undecided(window):
                queries.extend(itertools.product(*window))
    if not queries:
        return [[0] * len(lattice) for lattice in lattices]
    columns = np.array(queries, dtype=np.int64).T
    scores = model.score(columns[0], columns[1], columns[2])

    choices = []
    offset = 0
    for lattice in lattices:
        lattice_scores: list[npt.NDArray[np.float64] | None] = []
        for window in _windows(lattice):
            if _is_undecided(window):
                shape = tuple(len(candidates) for candidates in window)
                size = shape[0] * shape[1] * shape[2]
                lattice_scores.append(scores[offset : offset + size].reshape(shape))
                offset += size
            else:
                lattice_scores.append(None)
        choices.append(_find_best_path(lattice_scores))
    return choices


def _windows(lattice: Lattice) -> Iterator[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
    padded = (_NO_CONTEXT, _NO_CONTEXT, *lattice)
    return zip(padded, padded[1:], lattice, strict=False)


def _is_undecided(window: tuple[tuple[int, ...], ...]) -> bool:
    return any(len(candidates) > 1 for candidates in window)


def _find_best_path(position_scores: Sequence[npt.NDArray[np.float64] | None]) -> list[int]:
    """Run second-order Viterbi search.

    Args:
        position_scores: For each position, scores indexed by the candidates two
            words back, one word back and at the position. None means that there is
            only one path through all three.
    """
    # best_scores[i, j] is the best path ending in candidates i and j.
    best_scores = np.zeros((1, 1))
    back_pointers: list[npt.NDArray[np.int64] | None] = []
    for scores in position_scores:
        if scores is None:
            back_pointers.append(None)
            continue
        totals = best_scores[:, :, np.newaxis] + scores
        back_pointers.append(totals.argmax(axis=0))
        best_scores = totals.max(axis=0)

    previous, current = divmod(int(best_scores.argmax()), best_scores.shape[1])
    path = []
    for pointers in reversed(back_pointers):
        path.append(current)
        before = 0 if pointers is None else int(pointers[previous, current])
        previous, current = before, previous
    return path[::-1]
