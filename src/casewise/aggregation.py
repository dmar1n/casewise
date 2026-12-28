"""Merging data from many blocks with DuckDB, which can spill to disk."""

import contextlib
import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self, TypeAlias

import numpy as np
import numpy.typing as npt

from casewise import constants, counting, exceptions, language_model, smoothing

if TYPE_CHECKING:
    import duckdb

_DuckDBSettings: TypeAlias = dict[str, str | bool | int | float | list[str]]

_WORD_SHARDS: Final = "words-*.parquet"
_SENTENCE_SHARDS: Final = "sentences-*.parquet"
_ROWS_PER_FETCH: Final = 10_000
_CREATE_TABLES: Final = """
    CREATE TABLE ngrams (length INTEGER, key UBIGINT, n BIGINT);
    CREATE TABLE contexts (length INTEGER, context UBIGINT, total BIGINT);
    CREATE TABLE continuations
        (length INTEGER, key UBIGINT, n BIGINT, occurrences BIGINT);
    CREATE TABLE continuation_contexts
        (length INTEGER, context UBIGINT, total BIGINT);
    CREATE MACRO counts_of(ngram_length, use_continuations) AS TABLE
        SELECT key, n, n AS occurrences
        FROM ngrams
        WHERE length = ngram_length AND NOT use_continuations
        UNION ALL
        SELECT key, n, occurrences
        FROM continuations
        WHERE length = ngram_length AND use_continuations;
    CREATE MACRO contexts_of(ngram_length, use_continuations) AS TABLE
        SELECT context, total
        FROM contexts
        WHERE length = ngram_length AND NOT use_continuations
        UNION ALL
        SELECT context, total
        FROM continuation_contexts
        WHERE length = ngram_length AND use_continuations;
    CREATE MACRO discounted(n, one, two, more) AS
        n - CASE n WHEN 1 THEN one WHEN 2 THEN two ELSE more END;
"""
_MERGE_WORDS: Final = """
    SELECT word, sum(n)::BIGINT AS n
    FROM read_parquet($shards)
    GROUP BY word
    ORDER BY n DESC, word
    LIMIT $max_words
"""
_MERGE_NGRAMS: Final = """
    INSERT INTO ngrams
    SELECT $length, key, sum(n)::BIGINT
    FROM read_parquet($shards)
    GROUP BY key
"""
# The last word takes the lowest bits, so dividing by the ID range removes it.
_COUNT_CONTEXTS: Final = """
    INSERT INTO contexts
    SELECT $length, key // $id_range::UBIGINT AS context, sum(n)::BIGINT
    FROM ngrams
    WHERE length = $length
    GROUP BY context
"""
# An n-gram that starts a run has no word before it. That counts as one more kind of
# word, because otherwise n-grams found only there would seem never to occur.
_COUNT_CONTINUATIONS: Final = """
    INSERT INTO continuations
    WITH extended AS (
        SELECT key % $divisor::UBIGINT AS key, count(*) AS n, sum(n) AS total
        FROM ngrams
        WHERE length = $length + 1
        GROUP BY ALL
    )
    SELECT
        $length,
        ngrams.key,
        coalesce(extended.n, 0) + (ngrams.n > coalesce(extended.total, 0))::BIGINT,
        ngrams.n
    FROM ngrams
    LEFT JOIN extended ON extended.key = ngrams.key
    WHERE ngrams.length = $length
"""
_COUNT_CONTINUATION_CONTEXTS: Final = """
    INSERT INTO continuation_contexts
    SELECT $length, key // $id_range::UBIGINT AS context, sum(n)::BIGINT
    FROM continuations
    WHERE length = $length
    GROUP BY context
"""
_COUNTS_OF_COUNTS: Final = """
    SELECT
        count(*) FILTER (n = 1),
        count(*) FILTER (n = 2),
        count(*) FILTER (n = 3),
        count(*) FILTER (n = 4)
    FROM counts_of($length, $use_continuations)
"""
# In the vote queries, removing the n-gram itself leaves n - 1 of total - 1 uses.
_BIGRAM_VOTES: Final = """
    WITH estimates AS (
        SELECT
            g2.n,
            coalesce((g2.n - 1) / nullif(c2.total - 1, 0), 0) AS bigram,
            coalesce((g1.n - 1) / nullif(c1.total - 1, 0), 0) AS unigram
        FROM ngrams g2
        JOIN contexts c2 ON c2.length = 2 AND c2.context = g2.key // $id_range::UBIGINT
        JOIN ngrams g1 ON g1.length = 1 AND g1.key = g2.key % $id_range::UBIGINT
        JOIN contexts c1 ON c1.length = 1
        WHERE g2.length = 2
    )
    SELECT
        coalesce(sum(n) FILTER (unigram >= bigram), 0)::BIGINT,
        coalesce(sum(n) FILTER (bigram > unigram), 0)::BIGINT
    FROM estimates
"""
_TRIGRAM_VOTES: Final = """
    WITH estimates AS (
        SELECT
            g3.n,
            coalesce((g3.n - 1) / nullif(c3.total - 1, 0), 0) AS trigram,
            coalesce((g2.n - 1) / nullif(c2.total - 1, 0), 0) AS bigram,
            coalesce((g1.n - 1) / nullif(c1.total - 1, 0), 0) AS unigram
        FROM ngrams g3
        JOIN contexts c3 ON c3.length = 3 AND c3.context = g3.key // $id_range::UBIGINT
        JOIN ngrams g2
            ON g2.length = 2
            AND g2.key = g3.key % ($id_range::UBIGINT * $id_range::UBIGINT)
        JOIN contexts c2 ON c2.length = 2 AND c2.context = g2.key // $id_range::UBIGINT
        JOIN ngrams g1 ON g1.length = 1 AND g1.key = g3.key % $id_range::UBIGINT
        JOIN contexts c1 ON c1.length = 1
        WHERE g3.length = 3
    )
    SELECT
        coalesce(sum(n) FILTER (unigram >= greatest(bigram, trigram)), 0)::BIGINT,
        coalesce(
            sum(n) FILTER (bigram > unigram AND bigram >= trigram), 0
        )::BIGINT,
        coalesce(
            sum(n) FILTER (trigram > greatest(unigram, bigram)), 0
        )::BIGINT
    FROM estimates
"""
_SELECT_NGRAMS: Final = """
    WITH members AS (
        SELECT
            key,
            (discounted(n, $one, $two, $more) / total)::FLOAT AS frequency,
            key % $id_range::UBIGINT AS last_word,
            (key // $id_range::UBIGINT) % $id_range::UBIGINT AS second_last_word,
            key // ($id_range::UBIGINT * $id_range::UBIGINT) AS third_last_word
        FROM counts_of($length, $use_continuations)
        JOIN contexts_of($length, $use_continuations)
            ON context = key // $id_range::UBIGINT
        WHERE occurrences >= $min_count
    )
    SELECT key, frequency
    FROM members
    WHERE (
        last_word IN (SELECT id FROM required)
        OR second_last_word IN (SELECT id FROM required)
        OR ($length = 3 AND third_last_word IN (SELECT id FROM required))
    )
    AND last_word NOT IN (SELECT id FROM excluded)
    AND second_last_word NOT IN (SELECT id FROM excluded)
    AND third_last_word NOT IN (SELECT id FROM excluded)
    ORDER BY key
"""
# The weight is the probability that discounting and dropped n-grams leave over. If a
# context has only one casing and no n-gram was kept for it, the weight is the same for
# every candidate and cannot change the result.
_SELECT_BACKOFF_WEIGHTS: Final = """
    WITH members AS (
        SELECT
            key // $id_range::UBIGINT AS context,
            occurrences >= $min_count AS is_kept,
            discounted(n, $one, $two, $more) AS mass,
            key % $id_range::UBIGINT IN (SELECT id FROM required) AS is_required
        FROM counts_of($length, $use_continuations)
    ),
    weights AS (
        SELECT
            context,
            coalesce(sum(mass) FILTER (is_kept), 0) AS kept,
            bool_or(is_kept AND is_required) AS has_ngrams
        FROM members
        GROUP BY context
    )
    SELECT context AS key, (1 - kept / total)::FLOAT AS weight
    FROM weights
    JOIN contexts_of($length, $use_continuations) USING (context)
    WHERE (
        has_ngrams
        OR context % $id_range::UBIGINT IN (SELECT id FROM required)
        OR context // $id_range::UBIGINT IN (SELECT id FROM required)
    )
    AND context % $id_range::UBIGINT NOT IN (SELECT id FROM excluded)
    AND context // $id_range::UBIGINT NOT IN (SELECT id FROM excluded)
    ORDER BY key
"""

# Casings that are equally frequent need a fixed order, so that results are repeatable.
_MERGE_SENTENCES: Final = """
    INSERT INTO sentences
    WITH variants AS (
        SELECT key, sentence, sum(n) AS n
        FROM read_parquet($shards)
        GROUP BY key, sentence
    )
    SELECT key, first(sentence ORDER BY n DESC, sentence)
    FROM variants
    GROUP BY key
"""


def write_sentence_counts(counts: Mapping[str, int], keys: Sequence[int], directory: Path, block: int) -> None:
    """Save the sentences of one block for `SentenceStore.merge_sentences`.

    Args:
        counts: Number of occurrences by sentence.
        keys: For each sentence, a 64-bit number shared by all of its casings.
        directory: Directory of the store.
        block: Index of the block.
    """
    if not counts:
        return  # DuckDB cannot tell the column types of an empty shard.
    _write_shard(
        {
            "key": np.array(keys, dtype=np.uint64),
            "sentence": np.array(list(counts), dtype=object),
            "n": np.fromiter(counts.values(), np.int64, len(counts)),
        },
        directory / f"sentences-{block:08}.parquet",
    )


def write_word_counts(counts: Mapping[str, int], directory: Path, block: int) -> None:
    """Save the word counts of one block for `CountStore.merge_words`.

    Args:
        counts: Word counts from the block.
        directory: Directory to write the shard in.
        block: Index of the block.
    """
    if not counts:
        return  # DuckDB cannot tell the column types of an empty shard.
    words = np.array(list(counts), dtype=object)
    _write_shard(
        {"word": words, "n": np.fromiter(counts.values(), np.int64, len(counts))},
        directory / f"words-{block:08}.parquet",
    )


def write_ngram_counts(counts: Sequence[counting.NgramCounts], directory: Path, block: int) -> None:
    """Save the n-gram counts of one block for `CountStore.merge_ngrams`.

    Args:
        counts: Counts for each n-gram length.
        directory: Directory to write the shards in.
        block: Index of the block.
    """
    for length, (keys, key_counts) in enumerate(counts, start=1):
        _write_shard({"key": keys, "n": key_counts}, directory / f"ngrams{length}-{block:08}.parquet")


class SentenceStore:
    """Distinct sentences of a raw text, kept in a temporary DuckDB database.

    Call `merge_sentences` first, then `read_shuffled`.
    """

    def __init__(self, connection: "duckdb.DuckDBPyConnection", directory: Path) -> None:
        """Use an open connection and the directory that holds the shards.

        Args:
            connection: Open DuckDB connection.
            directory: Directory containing the shards.
        """
        self._connection = connection
        self._directory = directory

    @classmethod
    @contextlib.contextmanager
    def open(cls, directory: Path, memory_limit: str, threads: int) -> Iterator[Self]:
        """Open a store and close it on leaving the context.

        Args:
            directory: Existing directory for the shards, database and spilled data.
            memory_limit: Memory DuckDB may use before spilling, such as ``"12GB"``.
            threads: Number of DuckDB threads.

        Yields:
            The open sentence store.

        DuckDB must be installed to open a store.
        """
        with _open_database(directory, memory_limit, threads) as connection:
            yield cls(connection, directory)

    def merge_sentences(self) -> int:
        """Keep the most frequent casing of each sentence and delete the shards.

        Returns:
            The number of distinct sentences.
        """
        self._connection.execute("CREATE TABLE sentences (key UBIGINT, sentence VARCHAR)")
        shards = list(self._directory.glob(_SENTENCE_SHARDS))
        # A text without usable sentences has no shards, which DuckDB would report as
        # an error.
        if not shards:
            return 0
        self._connection.execute(_MERGE_SENTENCES, {"shards": str(self._directory / _SENTENCE_SHARDS)})
        for shard in shards:
            shard.unlink()
        [(sentences,)] = self._connection.execute("SELECT count(*) FROM sentences").fetchall()
        return int(sentences)

    def read_shuffled(self) -> Iterator[str]:
        """Yield the sentences in the order of their keys, without loading them all.

        Yields:
            Sentences ordered by their keys.
        """
        result = self._connection.execute("SELECT sentence FROM sentences ORDER BY key")
        while rows := result.fetchmany(_ROWS_PER_FETCH):
            for (sentence,) in rows:
                yield sentence


@dataclasses.dataclass(frozen=True, kw_only=True)
class Estimation:
    """How to turn the counts of one n-gram length into frequencies.

    Attributes:
        discounts: Amounts to subtract from the counts.
        use_continuations: Count the different words found before an n-gram instead of
            its occurrences. `CountStore.count_continuations` must have run.
    """

    discounts: smoothing.Discounts = dataclasses.field(default_factory=smoothing.Discounts)
    use_continuations: bool = False


_RELATIVE_FREQUENCY: Final = Estimation()


@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class NgramSelection:
    """Which n-grams of one length to keep in a model.

    Attributes:
        length: Number of words in the n-gram: 2 or 3.
        min_count: Leave out n-grams that occur less often.
        required_ids: Leave out n-grams that contain none of these words.
        excluded_ids: Words that are never candidates, so never looked up.
    """

    length: int
    min_count: int
    required_ids: npt.NDArray[np.int64]
    excluded_ids: npt.NDArray[np.int64]


class CountStore:
    """Merged counts of a whole corpus, kept in a temporary DuckDB database.

    Call `merge_words` first, then `merge_ngrams`, then the remaining methods.
    """

    def __init__(self, connection: "duckdb.DuckDBPyConnection", directory: Path) -> None:
        """Use an open connection and the directory that holds the shards.

        Args:
            connection: Open DuckDB connection.
            directory: Directory containing the shards.
        """
        self._connection = connection
        self._directory = directory
        self._votes: dict[int, tuple[int, ...]] = {}
        self._counted_continuations: set[int] = set()

    @classmethod
    @contextlib.contextmanager
    def open(cls, directory: Path, memory_limit: str, threads: int) -> Iterator[Self]:
        """Open a store and close it on leaving the context.

        Args:
            directory: Existing directory for the shards, database and spilled data.
            memory_limit: Memory DuckDB may use before spilling, such as ``"12GB"``.
            threads: Number of DuckDB threads.

        Yields:
            The open count store.

        DuckDB must be installed to open a store.
        """
        with _open_database(directory, memory_limit, threads) as connection:
            yield cls(connection, directory)

    def merge_words(self, max_words: int) -> dict[str, int]:
        """Return the counts of the most frequent words, at most ``max_words``.

        Args:
            max_words: Maximum number of words to keep.

        Returns:
            Counts of the most frequent words.
        """
        # An empty corpus has no shards, which DuckDB would report as an error.
        if not any(self._directory.glob(_WORD_SHARDS)):
            return {}
        columns = self._connection.execute(
            _MERGE_WORDS, {"shards": str(self._directory / _WORD_SHARDS), "max_words": max_words}
        ).fetchnumpy()
        return dict(zip(columns["word"].tolist(), columns["n"].tolist(), strict=True))

    def merge_ngrams(self, order: int) -> None:
        """Merge the n-gram shards, count each context and delete the shards.

        Args:
            order: Highest n-gram length to merge.
        """
        self._connection.execute(_CREATE_TABLES)
        for length in range(1, order + 1):
            pattern = f"ngrams{length}-*.parquet"
            self._connection.execute(_MERGE_NGRAMS, {"length": length, "shards": str(self._directory / pattern)})
            for shard in self._directory.glob(pattern):
                shard.unlink()
            self._connection.execute(_COUNT_CONTEXTS, {"length": length, "id_range": constants.MAX_WORD_IDS})

    def word_frequencies(self, size: int) -> language_model.Frequencies:
        """Return the relative frequency by word ID, for IDs below ``size``.

        Args:
            size: Number of word IDs in the vocabulary.

        Returns:
            Relative frequencies indexed by word ID.
        """
        return self._unigram_frequencies(size, _RELATIVE_FREQUENCY)

    def continuation_frequencies(self, size: int) -> language_model.Frequencies:
        """Return how much of all variety in the words before belongs to each word.

        The array is indexed by word ID, for IDs below ``size``. Call
        `count_continuations` first.

        Args:
            size: Number of word IDs in the vocabulary.

        Returns:
            Continuation frequencies indexed by word ID.
        """
        return self._unigram_frequencies(size, Estimation(use_continuations=True))

    def count_continuations(self, order: int) -> None:
        """Count the different words found before each n-gram shorter than ``order``.

        Counts that exist already are reused.

        Args:
            order: Highest n-gram length whose preceding-word counts are needed.
        """
        for length in set(range(1, order)) - self._counted_continuations:
            self._connection.execute(
                _COUNT_CONTINUATIONS, {"length": length, "divisor": constants.MAX_WORD_IDS**length}
            )
            self._connection.execute(
                _COUNT_CONTINUATION_CONTEXTS, {"length": length, "id_range": constants.MAX_WORD_IDS}
            )
            self._counted_continuations.add(length)

    def counts_of_counts(self, length: int, *, use_continuations: bool) -> tuple[int, ...]:
        """Return how many n-grams have a count of 1, 2, 3 and 4.

        Args:
            length: N-gram length to inspect.
            use_continuations: Whether to use continuation counts.

        Returns:
            Counts for n-gram counts one through four.
        """
        [counts] = self._connection.execute(
            _COUNTS_OF_COUNTS, {"length": length, "use_continuations": use_continuations}
        ).fetchall()
        return tuple(counts)

    def _unigram_frequencies(self, size: int, estimation: Estimation) -> language_model.Frequencies:
        columns = self._connection.execute(
            "SELECT key, n FROM counts_of(1, $use_continuations)", {"use_continuations": estimation.use_continuations}
        ).fetchnumpy()
        frequencies = np.zeros(size, dtype=np.float64)
        frequencies[columns["key"].astype(np.int64)] = columns["n"]
        total = frequencies.sum()
        return (frequencies / total if total else frequencies).astype(np.float32)

    def interpolation_votes(self, order: int) -> tuple[int, ...]:
        """Collect votes over all n-grams of one length, for `smoothing`.

        Ties go to the shorter n-gram, which is more likely to occur in new text.

        Args:
            order: N-gram length to collect votes for.

        Returns:
            Vote counts for each candidate n-gram length.
        """
        if order == 1:
            return (1,)
        if order in self._votes:
            return self._votes[order]
        # fetchall() completes the query, which frees the connection for the next one.
        [votes] = self._connection.execute(
            _BIGRAM_VOTES if order == 2 else _TRIGRAM_VOTES, {"id_range": constants.MAX_WORD_IDS}
        ).fetchall()
        self._votes[order] = tuple(votes)
        return self._votes[order]

    def ngram_table(
        self, selection: NgramSelection, estimation: Estimation = _RELATIVE_FREQUENCY
    ) -> language_model.NgramTable:
        """Return the selected n-grams with their frequencies.

        Args:
            selection: Which n-grams to keep.
            estimation: How to calculate their frequencies.

        Returns:
            Selected n-gram keys and frequencies.
        """
        columns = self._select(_SELECT_NGRAMS, selection, estimation)
        return language_model.NgramTable(
            np.asarray(columns["key"], dtype=np.uint64), np.asarray(columns["frequency"], dtype=np.float32)
        )

    def backoff_table(self, selection: NgramSelection, estimation: Estimation) -> language_model.NgramTable:
        """Return the weight of shorter n-grams for each context.

        The arguments must be those given to `ngram_table`. The keys of the result are
        contexts, which are one word shorter than the n-grams.

        Args:
            selection: Which n-grams to keep.
            estimation: How to calculate their frequencies.

        Returns:
            Context keys and their backoff weights.
        """
        columns = self._select(_SELECT_BACKOFF_WEIGHTS, selection, estimation)
        return language_model.NgramTable(
            np.asarray(columns["key"], dtype=np.uint64), np.asarray(columns["weight"], dtype=np.float32)
        )

    def _select(
        self, query: str, selection: NgramSelection, estimation: Estimation
    ) -> Mapping[str, npt.NDArray[np.generic]]:
        with self._registered("required", selection.required_ids), self._registered("excluded", selection.excluded_ids):
            return self._connection.execute(
                query,
                {
                    "length": selection.length,
                    "min_count": selection.min_count,
                    "id_range": constants.MAX_WORD_IDS,
                    "use_continuations": estimation.use_continuations,
                    **dataclasses.asdict(estimation.discounts),
                },
            ).fetchnumpy()

    @contextlib.contextmanager
    def _registered(self, name: str, ids: npt.NDArray[np.int64]) -> Iterator[None]:
        self._connection.register(name, {"id": ids.astype(np.uint64)})
        try:
            yield
        finally:
            self._connection.unregister(name)


def _open_database(directory: Path, memory_limit: str, threads: int) -> "duckdb.DuckDBPyConnection":
    """Open a temporary database that spills to its directory."""
    settings: _DuckDBSettings = {
        "memory_limit": memory_limit,
        "temp_directory": str(directory / "spill"),
        "threads": threads,
        "preserve_insertion_order": False,
    }
    return _connect(directory / "merged.duckdb", settings)


def _connect(database: Path | str, settings: _DuckDBSettings) -> "duckdb.DuckDBPyConnection":
    """Connect to DuckDB, importing it only now.

    Only preparing and training need DuckDB, so using a model must work without it.
    """
    try:
        import duckdb
    except ModuleNotFoundError as error:
        raise exceptions.MissingDependencyError(
            "Preparing and training need DuckDB, which is not installed. "
            "Install casewise with its 'train' extra: casewise[train]"
        ) from error
    return duckdb.connect(database, config=settings)


def _write_shard(columns: Mapping[str, npt.NDArray[np.generic]], path: Path) -> None:
    with _connect(":memory:", {"threads": 1}) as connection:
        connection.register("shard", dict(columns))
        connection.table("shard").write_parquet(str(path))
