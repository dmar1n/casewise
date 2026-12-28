"""Features that only newer versions of Python include."""

import itertools
import os
import sys
from collections.abc import Iterable, Iterator
from typing import TypeVar

__all__ = ["batched", "count_available_cpus"]

_Item = TypeVar("_Item")


def batched(items: Iterable[_Item], size: int) -> Iterator[list[_Item]]:
    """Yield lists of up to ``size`` items, reading the items as needed.

    Python 3.12 and newer offer the same as `itertools.batched`.

    Args:
        items: The items to divide.
        size: Most items in one list.

    Yields:
        The next items in order. Only the last list can be shorter than ``size``.

    Raises:
        ValueError: If the size is below 1.
    """
    if size < 1:
        raise ValueError(f"A batch needs at least one item, not {size}")
    remaining = iter(items)
    while batch := list(itertools.islice(remaining, size)):
        yield batch


def count_available_cpus() -> int:
    """Return the number of CPUs this process may use, which can be fewer than exist.

    Returns:
        The number of CPUs, or 1 if it is unknown.
    """
    if sys.version_info >= (3, 13):
        return os.process_cpu_count() or 1
    if sys.platform == "linux":
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
