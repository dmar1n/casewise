"""Measure the speed, memory and disk use of training on generated text.

The words follow a Zipf distribution but are drawn independently, so there are more
distinct n-grams than in real text of the same size. That makes the disk and merge
results pessimistic. The text says nothing about accuracy.

Example:
    uv run python benchmarks/measure_training.py --gigabytes 1 --work-dir ~/work
"""

import argparse
import concurrent.futures
import dataclasses
import functools
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Final

import numpy as np

import casewise

_VOCABULARY_SIZE: Final = 1_000_000
_ZIPF_EXPONENT: Final = 1.05
_WORDS_PER_LINE: Final = 20
_WORDS_PER_PART: Final = 4_000_000
_BYTES_PER_GIGABYTE: Final = 10**9
_POLL_SECONDS: Final = 0.5


@dataclasses.dataclass
class PeakUsage:
    """Highest values seen while polling.

    Attributes:
        memory: Resident bytes of this process and its descendants. Shared pages are
            counted once per process, so this overestimates.
        disk: Bytes in the work directory.
    """

    memory: int = 0
    disk: int = 0


def main() -> None:
    """Generate a corpus, train on it and print the measurements."""
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--gigabytes", type=float, default=0.1)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--memory-limit", default="12GB")
    parser.add_argument("--min-ngram-count", type=int, default=2)
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    with tempfile.TemporaryDirectory(dir=options.work_dir) as directory:
        root = Path(directory)
        corpus_paths = generate_corpus(root, options.gigabytes, options.workers)
        corpus_size = sum(path.stat().st_size for path in corpus_paths)
        training_dir = root / "training"
        training_dir.mkdir()
        model_path = root / "model"

        usage = PeakUsage()
        is_finished = threading.Event()
        poller = threading.Thread(target=_poll, args=(usage, training_dir, is_finished))
        poller.start()
        started = time.perf_counter()
        try:
            casewise.train(
                corpus_paths,
                model_path,
                casewise.TrainingConfig(min_ngram_count=options.min_ngram_count),
                limits=casewise.ResourceLimits(
                    workers=options.workers, memory_limit=options.memory_limit, work_dir=training_dir
                ),
            )
        finally:
            is_finished.set()
            poller.join()
        seconds = time.perf_counter() - started

        print(f"Corpus       {corpus_size / 1e9:8.2f} GB")
        print(f"Time         {seconds:8.1f} s")
        print(f"Speed        {corpus_size / 1e6 / seconds:8.1f} MB/s")
        print(f"Peak memory  {usage.memory / 1e9:8.2f} GB")
        print(f"Peak disk    {usage.disk / 1e9:8.2f} GB")
        print(f"Model        {_directory_size(model_path) / 1e9:8.2f} GB")


def generate_corpus(directory: Path, gigabytes: float, workers: int | None) -> list[Path]:
    """Write random text of about the given size as several files.

    Args:
        directory: Existing directory for the files.
        gigabytes: Approximate size of all files together.
        workers: Number of processes that write files, or None for the default of
            `concurrent.futures.ProcessPoolExecutor`.

    Returns:
        The paths of the files.
    """
    sample = directory / "part-0.txt"
    _write_part(0, directory=directory)
    parts = max(1, round(gigabytes * _BYTES_PER_GIGABYTE / sample.stat().st_size))
    with concurrent.futures.ProcessPoolExecutor(workers) as executor:
        list(executor.map(functools.partial(_write_part, directory=directory), range(1, parts)))
    return [directory / f"part-{index}.txt" for index in range(parts)]


def _write_part(index: int, *, directory: Path) -> None:
    words = _make_vocabulary()
    ranks = np.arange(1, _VOCABULARY_SIZE + 1, dtype=np.float64)
    cumulative = np.cumsum(ranks**-_ZIPF_EXPONENT)
    generator = np.random.default_rng(index)
    draws = generator.random(_WORDS_PER_PART) * cumulative[-1]
    chosen = words[np.searchsorted(cumulative, draws)]
    lines = chosen.reshape(-1, _WORDS_PER_LINE).tolist()
    with (directory / f"part-{index}.txt").open("w", encoding="utf-8") as file:
        file.writelines(" ".join(line) + " .\n" for line in lines)


def _make_vocabulary() -> np.ndarray[tuple[int], np.dtype[np.object_]]:
    """Return invented words, of which every fifth is a second casing of another."""
    generator = np.random.default_rng(0)
    letters = np.array(list("etaoinshrdlucmfwypvbgk"))
    codes = generator.integers(0, len(letters), (_VOCABULARY_SIZE, 10))
    lengths = generator.integers(3, 11, _VOCABULARY_SIZE).tolist()
    rows = ["".join(row) for row in letters[codes].tolist()]
    words = [row[:length] for row, length in zip(rows, lengths, strict=True)]
    for index in range(4, _VOCABULARY_SIZE, 5):
        words[index] = words[index - 4].capitalize()
    return np.array(words, dtype=object)


def _poll(usage: PeakUsage, directory: Path, is_finished: threading.Event) -> None:
    while not is_finished.wait(_POLL_SECONDS):
        usage.memory = max(usage.memory, _tree_memory(os.getpid()))
        usage.disk = max(usage.disk, _directory_size(directory))


def _tree_memory(process_id: int) -> int:
    process = Path("/proc") / str(process_id)
    try:
        resident_pages = int((process / "statm").read_text().split()[1])
        children = [
            int(child) for task in (process / "task").iterdir() for child in (task / "children").read_text().split()
        ]
    except OSError:
        return 0  # The process ended while it was being read.
    own_memory = resident_pages * os.sysconf("SC_PAGE_SIZE")
    return own_memory + sum(map(_tree_memory, children))


def _directory_size(directory: Path) -> int:
    size = 0
    for path in directory.rglob("*"):
        try:
            size += path.stat().st_size
        except FileNotFoundError:
            continue  # Temporary files may disappear while they are listed.
    return size


if __name__ == "__main__":
    main()
