import dataclasses
import itertools
from pathlib import Path
from typing import TypeAlias

import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import given
from hypothesis import strategies as st

from casewise import (
    aggregation,
    constants,
    counting,
    decoding,
    language_model,
    smoothing,
    tokenization,
    vocabulary,
)

PruningTables: TypeAlias = tuple[
    language_model.LanguageModel, language_model.LanguageModel, list[tuple[int, ...]]
]

TOKENIZER = tokenization.UnicodeTokenizer()
WORD_ID = st.integers(0, constants.MAX_WORD_IDS - 1)
VOCABULARY_SIZE = 6
UNIFORM_WEIGHT = 0.001
# Votes for "x a b y a c x a b y a c". For example, "b" after "x a" gets a trigram vote:
# "a" alone is followed by "b" and "c" equally often, while "x a" always gives "b".
VOTE_CASES = [(1, (1,)), (2, (1, 10)), (3, (1, 5, 4))]


PRUNING_TEXT = b"in New York a new car in York new New York car a new in car York"
PRUNING_WORDS = ["a", "car", "in", "New", "new", "York"]
PRUNING_ID_COUNT = constants.FIRST_WORD_ID + len(PRUNING_WORDS)
# The word IDs of "a", "car", "in", "new" or "New", and "York".
PRUNING_CANDIDATES: list[tuple[int, ...]] = [(6,), (7,), (8,), (10, 9), (11,)]
PRUNING_AMBIGUOUS_IDS = (9, 10)


@given(st.lists(st.tuples(WORD_ID, WORD_ID, WORD_ID), min_size=1))
def test_packed_ngrams_sort_like_their_words(
    ngrams: list[tuple[int, int, int]],
) -> None:
    columns = np.array(ngrams, dtype=np.int64).T

    keys = language_model.pack_ngrams(*columns)

    order = [ngrams[index] for index in np.argsort(keys, kind="stable")]
    assert order == sorted(ngrams)
    assert len(set(keys.tolist())) == len(set(ngrams))


def _random_model(seed: int) -> language_model.LanguageModel:
    generator = np.random.default_rng(seed)
    tables = []
    for length in (2, 3):
        ngrams = np.array(
            list(itertools.product(range(VOCABULARY_SIZE), repeat=length))
        )
        kept = ngrams[generator.random(len(ngrams)) < 0.5]
        tables.append(
            language_model.NgramTable(
                language_model.pack_ngrams(*kept.T),
                generator.random(len(kept)).astype(np.float32),
            )
        )
    return language_model.LanguageModel(
        weights=((0.999,), (0.4, 0.599), (0.2, 0.3, 0.499)),
        uniform_weight=UNIFORM_WEIGHT,
        word_frequencies=generator.random(VOCABULARY_SIZE).astype(np.float32),
        ngram_tables=tuple(tables),
    )


def _score_path(path: tuple[int, ...], model: language_model.LanguageModel) -> float:
    padded = np.array((constants.NO_WORD_ID,) * 2 + path)
    return float(model.score(padded[:-2], padded[1:-1], padded[2:]).sum())


CANDIDATES = st.lists(
    st.integers(0, VOCABULARY_SIZE - 1), min_size=1, max_size=3, unique=True
).map(tuple)


@given(
    lattices=st.lists(st.lists(CANDIDATES, max_size=5), max_size=3),
    seed=st.integers(0, 1000),
)
def test_decode_finds_the_same_optimum_as_brute_force(
    lattices: list[list[tuple[int, ...]]], seed: int
) -> None:
    model = _random_model(seed)

    choices = decoding.decode(lattices, model)

    for lattice, choice in zip(lattices, choices, strict=True):
        if not lattice:
            assert choice == []
            continue
        chosen = tuple(
            candidates[index] for candidates, index in zip(lattice, choice, strict=True)
        )
        best = max(_score_path(path, model) for path in itertools.product(*lattice))
        assert _score_path(chosen, model) == pytest.approx(best)


@pytest.mark.parametrize(("order", "expected"), VOTE_CASES)
def test_interpolation_votes_match_a_worked_example(
    tmp_path: Path, order: int, expected: tuple[int, ...]
) -> None:
    word_ids = vocabulary.index_words(["a", "b", "c", "x", "y"])
    counts = counting.count_ngrams(
        b"x a b y a c x a b y a c", TOKENIZER, word_ids, order
    )
    aggregation.write_ngram_counts(counts, tmp_path, block=0)

    with aggregation.CountStore.open(tmp_path, "1GB", threads=1) as store:
        store.merge_ngrams(order)

        assert store.interpolation_votes(order) == expected


def test_interpolation_weights_leave_room_for_unseen_words() -> None:
    weights = smoothing.interpolation_weights((1, 1, 2), UNIFORM_WEIGHT)

    assert weights == pytest.approx((0.24975, 0.24975, 0.4995))
    assert sum(weights) + UNIFORM_WEIGHT == pytest.approx(1)


def test_interpolation_weights_without_votes_use_word_frequencies() -> None:
    assert smoothing.interpolation_weights((0, 0), UNIFORM_WEIGHT) == pytest.approx(
        (0.999, 0.0)
    )


DISCOUNT_CASES = [
    # Base 10 / (10 + 2 * 5) = 0.5, for example 2 - 3 * 0.5 * 4 / 5 for a count of 2.
    ((10, 5, 4, 2), smoothing.Discounts(one=0.5, two=0.8, more=2.0)),
    # A repeated corpus can have no n-gram that occurs only once.
    ((0, 0, 7, 1), smoothing.Discounts(one=0.5, two=0.5, more=0.5)),
    # A formula that would give no discount at all is not used.
    ((2, 9, 1, 0), smoothing.Discounts(one=0.1, two=1.9666666666666668, more=3.0)),
    # Without n-grams that occur three times, there is nothing to divide by.
    ((4, 2, 0, 1), smoothing.Discounts(one=0.5, two=2.0, more=0.5)),
    ((1, 1, 6, 1), smoothing.Discounts(one=1 / 3, two=0.5, more=3 - 4 / 18)),
]


@pytest.mark.parametrize(("counts_of_counts", "expected"), DISCOUNT_CASES)
def test_kneser_ney_discounts_match_the_published_formula(
    counts_of_counts: tuple[int, ...], expected: smoothing.Discounts
) -> None:
    discounts = smoothing.kneser_ney_discounts(counts_of_counts)

    assert dataclasses.astuple(discounts) == pytest.approx(
        dataclasses.astuple(expected)
    )


def test_continuations_count_different_words_and_the_start_of_a_run(
    tmp_path: Path,
) -> None:
    # "a" follows "x", "y" and "b", and also starts the text. "b" only follows "a".
    word_ids = vocabulary.index_words(["a", "b", "x", "y"])
    counts = counting.count_ngrams(b"a b a b x a y a b", TOKENIZER, word_ids, 2)
    aggregation.write_ngram_counts(counts, tmp_path, block=0)

    with aggregation.CountStore.open(tmp_path, "1GB", threads=1) as store:
        store.merge_ngrams(2)
        store.count_continuations(2)
        frequencies = store.continuation_frequencies(10)

    assert frequencies[6:].tolist() == pytest.approx([4 / 7, 1 / 7, 1 / 7, 1 / 7])


@pytest.mark.parametrize("min_count", [1, 2])
def test_kneser_ney_probabilities_add_up_to_one(tmp_path: Path, min_count: int) -> None:
    # What discounting and dropped n-grams leave over must go to other words.
    model = _kneser_ney_model(tmp_path, min_count, everything=True)
    ids = np.arange(PRUNING_ID_COUNT)

    for before_previous in (constants.NO_WORD_ID, *ids.tolist()):
        for previous in ids:
            probabilities = np.exp(
                model.score(
                    np.full_like(ids, before_previous), np.full_like(ids, previous), ids
                )
            )
            assert probabilities.sum() == pytest.approx(1, abs=1e-5)


@given(data=st.data())
def test_kneser_ney_result_is_the_same_without_unambiguous_trigrams(
    kneser_ney_tables: tuple[
        language_model.KneserNeyModel, language_model.KneserNeyModel
    ],
    data: st.DataObject,
) -> None:
    full, pruned = kneser_ney_tables
    lattice = data.draw(st.lists(st.sampled_from(PRUNING_CANDIDATES), max_size=8))

    assert decoding.decode([lattice], pruned) == decoding.decode([lattice], full)


@given(data=st.data())
def test_dropping_unambiguous_trigrams_never_changes_the_result(
    pruning_tables: tuple[
        language_model.LanguageModel,
        language_model.LanguageModel,
        list[tuple[int, ...]],
    ],
    data: st.DataObject,
) -> None:
    full, pruned, candidates = pruning_tables
    lattice = data.draw(st.lists(st.sampled_from(candidates), max_size=8))

    assert decoding.decode([lattice], pruned) == decoding.decode([lattice], full)


def _select(
    length: int, required_ids: npt.NDArray[np.int64], min_count: int = 1
) -> aggregation.NgramSelection:
    return aggregation.NgramSelection(
        length=length,
        min_count=min_count,
        required_ids=required_ids,
        excluded_ids=np.array([], dtype=np.int64),
    )


@pytest.fixture(scope="module")
def pruning_tables(
    tmp_path_factory: pytest.TempPathFactory,
) -> PruningTables:
    """Return a full model, a pruned one, and the candidates of each word."""
    directory = tmp_path_factory.mktemp("pruning")
    counts = counting.count_ngrams(
        PRUNING_TEXT, TOKENIZER, vocabulary.index_words(PRUNING_WORDS), 3
    )
    aggregation.write_ngram_counts(counts, directory, block=0)
    with aggregation.CountStore.open(directory, "1GB", threads=1) as store:
        store.merge_ngrams(3)
        frequencies = store.word_frequencies(PRUNING_ID_COUNT)
        weights = tuple(
            smoothing.interpolation_weights((1,) * length, UNIFORM_WEIGHT)
            for length in (1, 2, 3)
        )
        everything = np.arange(PRUNING_ID_COUNT)
        bigrams = store.ngram_table(_select(2, everything))
        full, pruned = (
            language_model.LanguageModel(
                weights=weights,
                uniform_weight=UNIFORM_WEIGHT,
                word_frequencies=frequencies,
                ngram_tables=(
                    bigrams,
                    store.ngram_table(_select(3, required_ids)),
                ),
            )
            for required_ids in (everything, np.array(PRUNING_AMBIGUOUS_IDS))
        )
    assert len(pruned.ngram_tables[1].keys) < len(full.ngram_tables[1].keys)
    return full, pruned, PRUNING_CANDIDATES


@pytest.fixture(scope="module")
def kneser_ney_tables(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[language_model.KneserNeyModel, language_model.KneserNeyModel]:
    """Return a full model and a pruned one."""
    full, pruned = (
        _kneser_ney_model(
            tmp_path_factory.mktemp("kneser-ney"), min_count=1, everything=everything
        )
        for everything in (True, False)
    )
    assert len(pruned.ngram_tables[1].keys) < len(full.ngram_tables[1].keys)
    assert len(pruned.backoff_tables[1].keys) < len(full.backoff_tables[1].keys)
    return full, pruned


def _kneser_ney_model(
    directory: Path, min_count: int, *, everything: bool
) -> language_model.KneserNeyModel:
    """Return a model with all trigrams, or only those with an ambiguous word."""
    counts = counting.count_ngrams(
        PRUNING_TEXT, TOKENIZER, vocabulary.index_words(PRUNING_WORDS), 3
    )
    aggregation.write_ngram_counts(counts, directory, block=0)
    all_ids = np.arange(PRUNING_ID_COUNT)
    trigram_ids = all_ids if everything else np.array(PRUNING_AMBIGUOUS_IDS)
    with aggregation.CountStore.open(directory, "1GB", threads=1) as store:
        store.merge_ngrams(3)
        store.count_continuations(3)
        selections = (
            _select(2, all_ids, min_count),
            _select(3, trigram_ids, min_count),
        )
        estimations = [
            aggregation.Estimation(
                discounts=smoothing.Discounts(one=0.6, two=1.1, more=1.4),
                use_continuations=selection.length < 3,
            )
            for selection in selections
        ]
        pairs = list(zip(selections, estimations, strict=True))
        return language_model.KneserNeyModel(
            uniform_weight=UNIFORM_WEIGHT,
            word_frequencies=store.continuation_frequencies(PRUNING_ID_COUNT),
            ngram_tables=tuple(store.ngram_table(*pair) for pair in pairs),
            backoff_tables=tuple(store.backoff_table(*pair) for pair in pairs),
        )
