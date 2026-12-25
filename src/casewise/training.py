"""The training pipeline, from corpus files to a saved model."""

import contextlib
import dataclasses
import datetime
import functools
import importlib.metadata
import itertools
import logging
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np

from casewise import (
    aggregation,
    casing,
    constants,
    counting,
    exceptions,
    language_model,
    models,
    parallel,
    smoothing,
    storage,
    tokenization,
    vocabulary,
)

_LOGGER: Final = logging.getLogger("casewise")
_VOCABULARY_FILE: Final = "vocabulary.txt"


@dataclasses.dataclass(frozen=True, eq=False)
class CountedCorpus:
    """The counts of a corpus, from which several models can be built.

    Attributes:
        store: The merged counts.
        words: Vocabulary in word ID order.
        word_counts: Counts of all surface forms, including those that are too rare for
            the vocabulary.
        tokenizer_name: Tokenizer the corpus was split with.
        summary: Size of the corpus.
    """

    store: aggregation.CountStore
    words: Sequence[str]
    word_counts: Mapping[str, int]
    tokenizer_name: str
    summary: counting.TextSummary


def train(
    corpus_paths: Iterable[Path],
    model_path: Path,
    config: models.TrainingConfig | None = None,
    *,
    tokenizer: tokenization.Tokenizer | None = None,
    limits: models.ResourceLimits | None = None,
    overwrite: bool = False,
) -> None:
    """Train a model and save it.

    The corpus is read twice: once to choose the vocabulary and once to count
    n-grams. Intermediate counts go to a temporary directory that is removed at the
    end.

    Args:
        corpus_paths: Correctly cased UTF-8 text with one sentence per line, as
            plain, ``.gz`` or ``.zst`` files.
        model_path: Directory to create for the model.
        config: Settings that affect the model.
        tokenizer: Replacement for the default tokenizer. It must be picklable, and is
            needed again to load the model.
        limits: Machine resources to use.
        overwrite: Replace an existing model.

    Raises:
        CorpusError: If the corpus is not UTF-8 or contains nothing to learn from.
        FileExistsError: If the model path exists and may not be replaced.
        MissingDependencyError: If the ``train`` extra is not installed.
    """
    config = config or models.TrainingConfig()
    storage.check_target(model_path, overwrite=overwrite)
    with count_corpus(
        list(corpus_paths),
        config,
        tokenizer=tokenizer or tokenization.UnicodeTokenizer(),
        limits=limits or models.ResourceLimits(),
    ) as counted_corpus:
        model = build_model(counted_corpus, config)
        storage.save(model, model_path, overwrite=overwrite)
    _LOGGER.info("Saved the model to %s", model_path)


@contextlib.contextmanager
def count_corpus(
    paths: Sequence[Path],
    config: models.TrainingConfig,
    *,
    tokenizer: tokenization.Tokenizer,
    limits: models.ResourceLimits,
) -> Iterator[CountedCorpus]:
    """Count a corpus and delete the counts on leaving the context.

    Only the settings that decide the vocabulary and the order of ``config`` matter
    here. See `build_model` for the others.

    Raises:
        CorpusError: If the corpus is not UTF-8 or contains nothing to learn from.
        MissingDependencyError: If the ``train`` extra is not installed.
    """
    workers = parallel.count_workers(limits)
    with tempfile.TemporaryDirectory(
        dir=limits.work_dir, prefix="casewise-"
    ) as directory:
        work_dir = Path(directory)
        with aggregation.CountStore.open(
            work_dir, limits.memory_limit, workers
        ) as store:
            with parallel.create_executor(workers) as executor:
                run_on_blocks = functools.partial(
                    parallel.run_on_blocks,
                    executor=executor,
                    paths=paths,
                    block_size=limits.block_size,
                    queue_size=workers * limits.queued_blocks_per_worker,
                )
                _LOGGER.info("Counting words")
                summaries = run_on_blocks(
                    functools.partial(
                        _count_block_words, tokenizer=tokenizer, directory=work_dir
                    )
                )
                word_counts = store.merge_words(config.max_vocabulary_size)
                words = _choose_vocabulary(word_counts, config.min_word_count)
                _write_words(words, work_dir / _VOCABULARY_FILE)

                _LOGGER.info("Counting n-grams of %d surface forms", len(words))
                run_on_blocks(
                    functools.partial(
                        _count_block_ngrams,
                        tokenizer=tokenizer,
                        directory=work_dir,
                        order=config.order,
                    )
                )
            _LOGGER.info("Merging n-grams")
            store.merge_ngrams(config.order)
            yield CountedCorpus(
                store,
                words,
                word_counts,
                tokenizer.name,
                sum(summaries, start=counting.TextSummary()),
            )


def _choose_vocabulary(word_counts: Mapping[str, int], min_count: int) -> list[str]:
    if frequent_words := {
        word: count for word, count in word_counts.items() if count >= min_count
    }:
        return vocabulary.sort_words(frequent_words)
    raise exceptions.CorpusError(
        "The corpus has no words that occur often enough to learn from"
    )


def current_date() -> datetime.date:
    """Return the day in UTC, which does not depend on the settings of the machine."""
    return datetime.datetime.now(datetime.UTC).date()


def build_model(
    counted_corpus: CountedCorpus, config: models.TrainingConfig
) -> storage.SavedModel:
    """Build a model from the counts of a corpus.

    Args:
        counted_corpus: Counts made with the same ``min_word_count`` and
            ``max_vocabulary_size``, and at least the same order.
        config: Settings of the model.
    """
    store, words = counted_corpus.store, counted_corpus.words
    word_frequencies = store.word_frequencies(len(words) + constants.FIRST_WORD_ID)
    candidates = vocabulary.find_candidates(words, word_frequencies, config)
    ambiguous_ids = np.array(
        [
            constants.UNKNOWN_LOWER_ID,
            constants.UNKNOWN_TITLE_ID,
            constants.UNKNOWN_UPPER_ID,
            constants.UNKNOWN_MIXED_ID,
            *itertools.chain.from_iterable(
                word_ids for word_ids in candidates.values() if len(word_ids) > 1
            ),
        ],
        dtype=np.int64,
    )
    all_ids = np.arange(len(word_frequencies))
    candidate_ids = np.fromiter(
        itertools.chain.from_iterable(candidates.values()), dtype=np.int64
    )
    excluded_ids = np.setdiff1d(all_ids[constants.FIRST_WORD_ID :], candidate_ids)
    # The longest n-grams are only looked up when one of their words is ambiguous.
    # Shorter ones are also needed inside longer, ambiguous n-grams.
    selections = [
        aggregation.NgramSelection(
            length=length,
            min_count=config.min_ngram_count,
            required_ids=ambiguous_ids if length == config.order else all_ids,
            excluded_ids=excluded_ids,
        )
        for length in range(2, config.order + 1)
    ]
    if config.uses_kneser_ney:
        weights: tuple[tuple[float, ...], ...] = ()
        ngram_tables, kneser_ney = _estimate_kneser_ney(
            store, selections, len(word_frequencies)
        )
    else:
        weights = _estimate_weights(store, config)
        ngram_tables = tuple(store.ngram_table(selection) for selection in selections)
        kneser_ney = None
    rare_words = vocabulary.choose_rare_words(counted_corpus.word_counts, words, config)
    return storage.SavedModel(
        metadata=models.ModelMetadata(
            casewise_version=importlib.metadata.version("casewise"),
            training_date=current_date(),
            tokenizer_name=counted_corpus.tokenizer_name,
            statistics=models.TrainingStatistics(
                **dataclasses.asdict(counted_corpus.summary),
                vocabulary_size=len(words),
                rare_words=len(rare_words),
            ),
            config=config,
            weights=weights,
            capital_patterns=casing.learn_capital_patterns(
                words,
                min_words=config.min_pattern_words,
                min_share=config.min_pattern_share,
                max_prefix=config.max_pattern_prefix,
            ),
        ),
        words=list(words),
        rare_words=rare_words,
        word_frequencies=word_frequencies,
        ngram_tables=ngram_tables,
        kneser_ney=kneser_ney,
    )


def _estimate_weights(
    store: aggregation.CountStore, config: models.TrainingConfig
) -> tuple[tuple[float, ...], ...]:
    votes = [store.interpolation_votes(length) for length in range(1, config.order + 1)]
    _LOGGER.debug("Interpolation votes: %s", votes)
    return tuple(
        smoothing.interpolation_weights(length_votes, config.uniform_weight)
        for length_votes in votes
    )


def _estimate_kneser_ney(
    store: aggregation.CountStore,
    selections: Sequence[aggregation.NgramSelection],
    id_count: int,
) -> tuple[tuple[language_model.NgramTable, ...], storage.KneserNeyTables]:
    """Return the discounted n-grams and the tables that go with them."""
    order = selections[-1].length
    store.count_continuations(order)
    ngram_tables = []
    backoff_tables = []
    for selection in selections:
        # Only the longest n-grams are judged by how often they occur. Shorter ones
        # step in for unseen n-grams, so what counts is how freely they combine.
        use_continuations = selection.length < order
        counts_of_counts = store.counts_of_counts(
            selection.length, use_continuations=use_continuations
        )
        estimation = aggregation.Estimation(
            discounts=smoothing.kneser_ney_discounts(counts_of_counts),
            use_continuations=use_continuations,
        )
        _LOGGER.debug("Length %d: %s", selection.length, estimation)
        ngram_tables.append(store.ngram_table(selection, estimation))
        backoff_tables.append(store.backoff_table(selection, estimation))
    return tuple(ngram_tables), storage.KneserNeyTables(
        continuation_frequencies=store.continuation_frequencies(id_count),
        backoff_tables=tuple(backoff_tables),
    )


def _count_block_words(
    index: int, block: bytes, *, tokenizer: tokenization.Tokenizer, directory: Path
) -> counting.TextSummary:
    """Save the word counts of a block and return its size."""
    counts, summary = counting.count_words(block, tokenizer)
    aggregation.write_word_counts(counts, directory, index)
    return summary


def _count_block_ngrams(
    index: int,
    block: bytes,
    *,
    tokenizer: tokenization.Tokenizer,
    directory: Path,
    order: int,
) -> None:
    word_ids = _read_word_ids(directory / _VOCABULARY_FILE)
    counts = counting.count_ngrams(block, tokenizer, word_ids, order)
    aggregation.write_ngram_counts(counts, directory, index)


def _write_words(words: Iterable[str], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        file.writelines(f"{word}\n" for word in words)


@functools.cache
def _read_word_ids(path: Path) -> Mapping[str, int]:
    """Read the vocabulary once per worker process."""
    with path.open(encoding="utf-8", newline="") as file:
        return vocabulary.index_words(file.read().split("\n")[:-1])
