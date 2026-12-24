"""Parameters of the two methods for combining n-grams of different lengths."""

import dataclasses
from collections.abc import Sequence
from typing import Final

_FALLBACK_DISCOUNT: Final = 0.5


@dataclasses.dataclass(frozen=True, kw_only=True)
class Discounts:
    """How much to subtract from a count before turning it into a frequency.

    Attributes:
        one: Discount for n-grams that were counted once.
        two: Discount for n-grams that were counted twice.
        more: Discount for all other n-grams.
    """

    one: float = 0.0
    two: float = 0.0
    more: float = 0.0


def kneser_ney_discounts(counts_of_counts: Sequence[int]) -> Discounts:
    """Estimate the discounts of modified Kneser-Ney smoothing.

    Follows Chen and Goodman, "An empirical study of smoothing techniques for language
    modeling" (1999). The probability taken from n-grams that were seen goes to those
    that were not.

    Args:
        counts_of_counts: How many different n-grams were counted once, twice, three
            times and four times.

    Returns:
        The discounts. Where a small corpus gives no usable estimate, a fixed value is
        used.
    """
    once, twice, _, _ = counts_of_counts
    if not once or not twice:
        return Discounts(
            one=_FALLBACK_DISCOUNT, two=_FALLBACK_DISCOUNT, more=_FALLBACK_DISCOUNT
        )
    base = once / (once + 2 * twice)
    estimates = [
        _estimate_discount(count, counts_of_counts, base) for count in (1, 2, 3)
    ]
    return Discounts(one=estimates[0], two=estimates[1], more=estimates[2])


def _estimate_discount(
    count: int, counts_of_counts: Sequence[int], base: float
) -> float:
    current, following = counts_of_counts[count - 1 : count + 1]
    if not current:
        return _FALLBACK_DISCOUNT
    discount = count - (count + 1) * base * following / current
    # Without a discount, unseen words would have no probability at all.
    return discount if discount > 0 else _FALLBACK_DISCOUNT


def interpolation_weights(
    votes: Sequence[int], uniform_weight: float
) -> tuple[float, ...]:
    """Turn deleted-interpolation votes into weights.

    Deleted interpolation removes each n-gram from the corpus in turn and asks which
    length would then have predicted its last word best. That length receives as many
    votes as the n-gram has occurrences. `aggregation.CountStore.interpolation_votes`
    collects them.

    Args:
        votes: Votes for each length, starting with the unigram.
        uniform_weight: Weight reserved for the uniform distribution.

    Returns:
        One weight per length. With the uniform weight they add up to 1.
    """
    total = sum(votes)
    available = 1 - uniform_weight
    if total == 0:
        return (available, *(0.0 for _ in votes[1:]))
    return tuple(available * vote / total for vote in votes)
