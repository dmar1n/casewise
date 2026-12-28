"""Running tasks in worker processes."""

import collections
import concurrent.futures
import itertools
import logging
import multiprocessing
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Final, TypeVar

from casewise import compatibility, corpus, models

_LOGGER: Final = logging.getLogger("casewise")
_Result = TypeVar("_Result")


def count_workers(limits: models.ResourceLimits) -> int:
    """Return the number of worker processes to start.

    Args:
        limits: Machine resources to use.

    Returns:
        The configured number, or one worker for each available CPU.
    """
    return limits.workers or compatibility.count_available_cpus()


def create_executor(workers: int) -> concurrent.futures.ProcessPoolExecutor:
    """Return a pool of worker processes that works the same on every Python version.

    Args:
        workers: Number of processes.

    Returns:
        The pool. The caller must shut it down, for example with ``with``.
    """
    method = multiprocessing.get_start_method()
    if method == "fork":
        # The default on Linux before Python 3.14. A forked process can hang, because
        # it copies the locks of DuckDB's threads but not the threads themselves.
        method = "forkserver"
    return concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context(method))


def map_in_order(
    executor: concurrent.futures.Executor, task: Callable[..., _Result], *arguments: Iterable[object], buffer_size: int
) -> Iterator[_Result]:
    """Yield the results of a task in the order of its arguments.

    Unlike `Executor.map` before Python 3.14, this reads the arguments as needed, so
    they do not have to fit in memory together.

    Args:
        executor: Pool of workers.
        task: Function to run in the workers.
        *arguments: One iterable for each argument of the task.
        buffer_size: Number of tasks to submit ahead of the result being waited for.

    Yields:
        The result of the next task, as soon as it is ready.
    """
    calls = zip(*arguments, strict=False)
    pending = collections.deque(executor.submit(task, *call) for call in itertools.islice(calls, buffer_size))
    try:
        while pending:
            # Reading ahead before waiting keeps the workers busy.
            for call in itertools.islice(calls, 1):
                pending.append(executor.submit(task, *call))
            yield pending.popleft().result()
    finally:
        for future in pending:
            future.cancel()


def run_on_blocks(
    task: Callable[[int, bytes], _Result],
    *,
    executor: concurrent.futures.Executor,
    paths: Sequence[Path],
    block_size: int,
    queue_size: int,
) -> list[_Result]:
    """Call a task with the index and content of each block, and wait for all of them.

    Args:
        task: Picklable function to run in the workers.
        executor: Pool of worker processes.
        paths: Corpus files to read.
        block_size: Approximate size of a block in bytes.
        queue_size: Most blocks to read ahead, which limits memory use.

    Returns:
        The results in the order of the blocks. An error in a worker is raised here.
    """
    results = map_in_order(
        executor, task, itertools.count(), corpus.read_blocks(paths, block_size), buffer_size=queue_size
    )
    finished_results: list[_Result] = []
    for finished, result in enumerate(results, start=1):
        _LOGGER.debug("Finished block %d", finished)
        finished_results.append(result)
    return finished_results
