import concurrent.futures
import multiprocessing
from collections.abc import Iterator

import pytest

from casewise import compatibility, parallel

BUFFER_SIZE = 3


@pytest.fixture
def executor() -> Iterator[concurrent.futures.Executor]:
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        yield pool


def test_results_keep_the_order_of_the_arguments(
    executor: concurrent.futures.Executor,
) -> None:
    results = parallel.map_in_order(
        executor, pow, [2, 3, 4, 5], [5, 4, 3, 2], buffer_size=BUFFER_SIZE
    )

    assert list(results) == [32, 81, 64, 25]


def test_arguments_are_read_only_as_needed(
    executor: concurrent.futures.Executor,
) -> None:
    # A corpus can be larger than the memory, so its blocks must not pile up.
    read: list[int] = []

    def read_numbers() -> Iterator[int]:
        for number in range(100):
            read.append(number)
            yield number

    results = parallel.map_in_order(
        executor, str, read_numbers(), buffer_size=BUFFER_SIZE
    )

    assert next(results) == "0"
    assert len(read) == BUFFER_SIZE + 1


def test_an_error_in_a_worker_reaches_the_caller(
    executor: concurrent.futures.Executor,
) -> None:
    results = parallel.map_in_order(executor, int, ["1", "x"], buffer_size=BUFFER_SIZE)

    assert next(results) == 1
    with pytest.raises(ValueError, match="invalid literal"):
        next(results)


def _get_start_method() -> str:
    return multiprocessing.get_start_method()


def test_worker_processes_are_never_forked() -> None:
    # A forked worker can hang on a lock that a thread of DuckDB held. Forking is the
    # default on Linux before Python 3.14.
    with parallel.create_executor(1) as executor:
        method = executor.submit(_get_start_method).result()

    assert method in {"forkserver", "spawn"}


BATCHES = [([], []), ([1, 2], [[1, 2]]), ([1, 2, 3], [[1, 2], [3]])]


@pytest.mark.parametrize(("items", "expected"), BATCHES)
def test_batches_hold_all_items_in_order(
    items: list[int], expected: list[list[int]]
) -> None:
    assert list(compatibility.batched(items, 2)) == expected


def test_an_empty_batch_size_is_an_error_instead_of_lost_text() -> None:
    with pytest.raises(ValueError, match="at least one item"):
        list(compatibility.batched([1], 0))
