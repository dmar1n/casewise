"""Turning raw sentences into separate files for training and evaluation."""

import collections
import dataclasses
import functools
import gzip
import hashlib
import itertools
import logging
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Final

from casewise import (
    aggregation,
    casing,
    constants,
    corpus,
    exceptions,
    models,
    parallel,
    storage,
)

_LOGGER: Final = logging.getLogger("casewise")
_HASH_BYTES: Final = 8
# Higher levels take much longer and hardly make the files smaller.
_COMPRESSION_LEVEL: Final = 6


@dataclasses.dataclass(frozen=True, kw_only=True)
class PreparationReport:
    """What happened to the lines of the raw text.

    Attributes:
        lines: Number of lines read.
        empty: Lines dropped because they contain only white space or nothing.
        without_letters: Lines dropped because they contain no letter.
        upper_case: Lines dropped because they are entirely in upper case.
        duplicates: Lines dropped because the same sentence was kept already.
        training: Sentences written for training.
        validation: Sentences written for comparing models.
        test: Sentences written for the final evaluation.
    """

    lines: int
    empty: int
    without_letters: int
    upper_case: int
    duplicates: int
    training: int
    validation: int
    test: int


@dataclasses.dataclass(frozen=True, kw_only=True)
class _BlockSummary:
    """Line counts of one block, or of several added together."""

    lines: int = 0
    empty: int = 0
    without_letters: int = 0
    upper_case: int = 0

    def __add__(self, other: "_BlockSummary") -> "_BlockSummary":
        return _BlockSummary(
            lines=self.lines + other.lines,
            empty=self.empty + other.empty,
            without_letters=self.without_letters + other.without_letters,
            upper_case=self.upper_case + other.upper_case,
        )

    @property
    def usable(self) -> int:
        return self.lines - self.empty - self.without_letters - self.upper_case


def prepare(
    raw_paths: Iterable[Path],
    output_path: Path,
    config: models.PreparationConfig | None = None,
    *,
    limits: models.ResourceLimits | None = None,
) -> PreparationReport:
    """Clean raw sentences, then divide them into files for training and evaluation.

    Lines without letters and lines entirely in upper case are dropped, because no
    casing can be learned from them. Sentences that differ only in casing count as
    duplicates: the most frequent casing is kept, so that no sentence for evaluation
    also occurs in the training file.

    The sentences are shuffled. The order depends only on the sentences themselves, so
    the same text always gives the same files.

    Args:
        raw_paths: UTF-8 text with one sentence per line, as plain or ``.gz``
            files.
        output_path: Directory to create. It will contain ``train.txt.gz``,
            ``validation.txt.gz`` and ``test.txt.gz``. A file whose share is 0 is
            left out.
        config: How to divide the sentences.
        limits: Machine resources to use.

    Returns:
        The number of lines dropped for each reason and written to each file.

    Raises:
        CorpusError: If the text is not UTF-8 or has too few usable sentences.
        FileExistsError: If the output path exists.
        MissingDependencyError: If the ``train`` extra is not installed.
    """
    paths = list(raw_paths)
    config = config or models.PreparationConfig()
    limits = limits or models.ResourceLimits()
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists")

    workers = parallel.count_workers(limits)
    with tempfile.TemporaryDirectory(
        dir=limits.work_dir, prefix="casewise-"
    ) as directory:
        work_dir = Path(directory)
        with aggregation.SentenceStore.open(
            work_dir, limits.memory_limit, workers
        ) as store:
            _LOGGER.info("Reading sentences")
            with parallel.create_executor(workers) as executor:
                summaries = parallel.run_on_blocks(
                    functools.partial(_clean_block, directory=work_dir),
                    executor=executor,
                    paths=paths,
                    block_size=limits.block_size,
                    queue_size=workers * limits.queued_blocks_per_worker,
                )
            _LOGGER.info("Removing duplicates")
            kept = store.merge_sentences()
            sizes = _divide(kept, config)
            _LOGGER.info("Writing %d sentences", kept)
            _write_files(store.read_shuffled(), sizes, output_path)
    _LOGGER.info("Saved the corpus to %s", output_path)

    summary = sum(summaries, start=_BlockSummary())
    return PreparationReport(
        **dataclasses.asdict(summary),
        duplicates=summary.usable - kept,
        training=sizes[constants.TRAINING_FILE],
        validation=sizes[constants.VALIDATION_FILE],
        test=sizes[constants.TEST_FILE],
    )


def _clean_block(index: int, block: bytes, *, directory: Path) -> _BlockSummary:
    """Save the usable sentences of a block and count the other lines."""
    lines = corpus.decode_lines(block)
    if not lines[-1]:
        lines.pop()  # A final line break ends the last line; it does not start one.
    empty = without_letters = upper_case = 0
    counts: collections.Counter[str] = collections.Counter()
    for line in lines:
        sentence = line.strip()
        if not sentence:
            empty += 1
        elif not any(map(str.isalpha, sentence)):
            without_letters += 1
        elif sentence.isupper():
            upper_case += 1
        else:
            counts[sentence] += 1
    keys = [_hash_sentence(sentence) for sentence in counts]
    aggregation.write_sentence_counts(counts, keys, directory, index)
    return _BlockSummary(
        lines=len(lines),
        empty=empty,
        without_letters=without_letters,
        upper_case=upper_case,
    )


def _hash_sentence(sentence: str) -> int:
    """Return a number shared by all casings of a sentence.

    Sorting by it shuffles the sentences. Unlike `hash`, it is the same in every
    process and on every run.
    """
    key = casing.lookup_key(sentence).encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=_HASH_BYTES).digest()
    return int.from_bytes(digest)


def _divide(sentences: int, config: models.PreparationConfig) -> dict[str, int]:
    """Return the number of sentences for each file, in the order of writing.

    The test file comes first, so changing the share for validation does not change it.
    """
    test = _share_of(sentences, config.test_share)
    validation = _share_of(sentences, config.validation_share)
    training = sentences - test - validation
    if training < 1:
        raise exceptions.CorpusError(
            f"The text has too few usable sentences to divide: {sentences}"
        )
    return {
        constants.TEST_FILE: test,
        constants.VALIDATION_FILE: validation,
        constants.TRAINING_FILE: training,
    }


def _share_of(sentences: int, share: float) -> int:
    """Return the size of a part, with at least one sentence unless its share is 0."""
    return max(1, round(sentences * share)) if share else 0


def _write_files(
    sentences: Iterator[str], sizes: Mapping[str, int], output_path: Path
) -> None:
    """Write all files, so that the output directory is either complete or missing."""
    with storage.create_directory(output_path) as new_path:
        for name, size in sizes.items():
            if size:
                # Without a timestamp, the same text always gives the same files.
                with gzip.GzipFile(
                    new_path / name, "wb", _COMPRESSION_LEVEL, mtime=0
                ) as file:
                    file.writelines(
                        f"{sentence}\n".encode()
                        for sentence in itertools.islice(sentences, size)
                    )
