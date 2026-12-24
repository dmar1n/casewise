import csv
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

import casewise
from casewise.optimise import _is_chance, list_varied_settings
from tests import conftest

LIMITS = casewise.ResourceLimits(workers=2)
VALIDATION = ["we moved to New York", "we need new information", "he met Zork"]
SMALL_SPACE = casewise.SearchSpace(
    order=(1, 3),
    smoothing=("interpolation", "kneser-ney"),
    min_word_count=(1, 6),
    min_ngram_count=(1, 2),
    min_candidate_share=(),
)


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Return a training file and a validation file."""
    directory = tmp_path_factory.mktemp("texts")
    corpus_path, validation_path = directory / "train.txt", directory / "validation.txt"
    sentences = conftest.CONTEXT_CORPUS * conftest.REPETITIONS
    corpus_path.write_text("\n".join(sentences), encoding="utf-8")
    validation_path.write_text("\n".join(VALIDATION), encoding="utf-8")
    return corpus_path, validation_path


@pytest.fixture(scope="module")
def results(
    paths: tuple[Path, Path], tmp_path_factory: pytest.TempPathFactory
) -> tuple[casewise.OptimisationReport, Path]:
    """Return a report and the directory with its files."""
    corpus_path, validation_path = paths
    output_path = tmp_path_factory.mktemp("optimise") / "results"
    report = casewise.optimise(
        [corpus_path], [validation_path], output_path, SMALL_SPACE, limits=LIMITS
    )
    return report, output_path


def test_every_useful_combination_is_tried_once(
    results: tuple[casewise.OptimisationReport, Path],
) -> None:
    report, _ = results

    tried = [
        (
            trial.config.order,
            trial.config.smoothing,
            trial.config.min_word_count,
            trial.config.min_ngram_count,
        )
        for trial in report.trials
    ]
    # Single words have no n-grams to smooth or to leave out, so they count only once
    # for each vocabulary: 2 + 2 * 2 * 2 combinations, and the current settings.
    assert len(set(tried)) == len(tried) == 2 + 8 + 1
    assert report.baseline.config == casewise.TrainingConfig()


def test_the_log_explains_why_the_text_is_counted_again(
    paths: tuple[Path, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Counting starts again in the middle of the results, which looks like an error if
    # the log does not say what the new counts are for.
    corpus_path, validation_path = paths
    space = casewise.SearchSpace(
        order=(1, 2),
        smoothing=(),
        min_word_count=(1, 2),
        min_ngram_count=(),
        min_candidate_share=(),
    )
    config = casewise.TrainingConfig(order=2, min_word_count=2, max_vocabulary_size=50)

    with caplog.at_level(logging.INFO, logger="casewise"):
        casewise.optimise(
            [corpus_path],
            [validation_path],
            tmp_path / "results",
            space,
            config=config,
            limits=LIMITS,
        )

    messages = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("Counting the text")
    ]
    assert messages == [
        "Counting the text for min_word_count 1 and max_vocabulary_size 50 "
        "(combinations 1 to 2)",
        "Counting the text for min_word_count 2 and max_vocabulary_size 50 "
        "(combinations 3 to 4)",
    ]


def test_scores_are_those_of_a_normally_trained_model(
    results: tuple[casewise.OptimisationReport, Path],
    paths: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    # Building models from shared counts must not be a source of differences.
    report, _ = results
    corpus_path, _ = paths
    for number, trial in enumerate(report.choices):
        model_path = tmp_path / str(number)
        casewise.train([corpus_path], model_path, trial.config, limits=LIMITS)

        model = casewise.Truecaser.load(model_path)
        size = sum(file.stat().st_size for file in model_path.iterdir())
        assert casewise.evaluate(model, VALIDATION) == trial.report
        assert size == trial.size


def test_no_choice_is_beaten_by_another_model(
    results: tuple[casewise.OptimisationReport, Path],
) -> None:
    report, _ = results

    for choice in report.choices:
        assert not [
            trial
            for trial in report.trials
            if trial.report.accuracy >= choice.report.accuracy
            and trial.size < choice.size
        ]
    assert report.choices[0].report.accuracy == report.trials[0].report.accuracy
    assert report.choices[0].is_close_to_best


def test_a_settings_file_leads_to_the_chosen_model(
    results: tuple[casewise.OptimisationReport, Path],
) -> None:
    report, output_path = results

    settings = casewise.load_settings(output_path / "1.json")

    assert settings.training == report.choices[0].config
    assert settings.resources == LIMITS


def test_all_results_are_saved(
    results: tuple[casewise.OptimisationReport, Path],
) -> None:
    report, output_path = results

    with (output_path / "all.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == len(report.trials)
    assert [row["settings_file"] for row in rows if row["settings_file"]] == [
        f"{number}.json" for number in range(1, len(report.choices) + 1)
    ]
    assert float(rows[0]["accuracy"]) == report.trials[0].report.accuracy


def test_varied_settings_leave_out_what_is_always_the_same(
    results: tuple[casewise.OptimisationReport, Path],
) -> None:
    report, _ = results

    assert list_varied_settings(report.trials) == [
        "order",
        "smoothing",
        "min_word_count",
        "min_ngram_count",
    ]


def test_a_failed_evaluation_leaves_nothing_behind(
    paths: tuple[Path, Path], tmp_path: Path
) -> None:
    corpus_path, _ = paths
    validation_path = tmp_path / "validation.txt"
    validation_path.write_text("123\n", encoding="utf-8")
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    space = casewise.SearchSpace(min_word_count=(1,), min_candidate_share=())
    limits = casewise.ResourceLimits(workers=1, work_dir=work_dir)

    with pytest.raises(ValueError, match="no words to compare"):
        casewise.optimise(
            [corpus_path],
            [validation_path],
            tmp_path / "results",
            space,
            limits=limits,
        )

    assert not (tmp_path / "results").exists()
    assert list(work_dir.iterdir()) == []


def test_an_existing_directory_is_never_changed(
    paths: tuple[Path, Path], tmp_path: Path
) -> None:
    corpus_path, validation_path = paths

    with pytest.raises(FileExistsError, match="already exists"):
        casewise.optimise([corpus_path], [validation_path], tmp_path, limits=LIMITS)


def test_impossible_values_are_rejected_before_any_work_starts() -> None:
    with pytest.raises(ValueError, match="less than or equal to 3"):
        casewise.SearchSpace(order=(2, 4))


CHANCE_CASES = [
    # 12 to 8 is an ordinary result for 20 throws of a coin; 18 to 2 is not.
    ([1] * 12 + [0] * 8, [0] * 12 + [1] * 8, True),
    ([1] * 18 + [0] * 2, [0] * 18 + [1] * 2, False),
    # Words that both models get wrong say nothing about which one is better.
    ([1] * 100 + [1] * 18 + [0] * 2, [1] * 100 + [0] * 18 + [1] * 2, False),
    ([1, 0, 1], [1, 0, 1], True),
]


@pytest.mark.parametrize(("first", "second", "expected"), CHANCE_CASES)
def test_chance_is_judged_by_the_words_that_only_one_model_gets_wrong(
    first: Sequence[int], second: Sequence[int], expected: bool
) -> None:
    errors, best = (
        np.packbits(np.array(values, dtype=np.uint8)) for values in (first, second)
    )

    assert _is_chance(errors, best) is expected


def test_settings_files_only_hold_what_training_needs(
    results: tuple[casewise.OptimisationReport, Path],
) -> None:
    _, output_path = results

    content = json.loads((output_path / "1.json").read_text(encoding="utf-8"))

    assert set(content) == {"training", "resources"}
