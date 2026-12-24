"""Comparing training settings to find the best ones for a corpus.

Counting the corpus takes most of the training time, but few settings change the counts.
The corpus is therefore counted once for each vocabulary, and all models with that
vocabulary are built from the same counts.
"""

import array
import contextlib
import csv
import dataclasses
import functools
import itertools
import json
import logging
import math
import shutil
import tempfile
import time
from collections.abc import Generator, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from casewise import (
    casing,
    corpus,
    evaluation,
    models,
    parallel,
    storage,
    tokenization,
    training,
    truecaser,
)

_LOGGER: Final = logging.getLogger("casewise")
_ALL_RESULTS_FILE: Final = "all.csv"
_CONFIDENCE_FACTOR: Final = 1.96
"""Standard errors on each side of an estimate that cover 95% of its likely values."""

_SPEED_TEST_LINES: Final = 10_000
_SPEED_TEST_ROUNDS: Final = 3


@dataclasses.dataclass(frozen=True, kw_only=True)
class Trial:
    """The result of one combination of settings.

    Attributes:
        config: The training settings.
        report: Scores on the validation text.
        size: Bytes the saved model takes on disk.
        is_close_to_best: Whether the difference from the most accurate model is small
            enough to be chance. The most accurate model itself is also marked.
        words_per_second: Speed of restoring text on one processor core, or None if it
            was not measured.
    """

    config: models.TrainingConfig
    report: evaluation.EvaluationReport
    size: int
    is_close_to_best: bool
    words_per_second: float | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class OptimisationReport:
    """The results of all combinations of settings.

    Attributes:
        choices: The trials worth considering, from the most to the least accurate. No
            other trial is at least as good in both accuracy and size.
        baseline: The trial with the settings to improve on. It may also be a choice.
        trials: All trials, from the most to the least accurate.
    """

    choices: Sequence[Trial]
    baseline: Trial
    trials: Sequence[Trial]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Candidate:
    """A saved model that waits for its evaluation."""

    config: models.TrainingConfig
    path: Path


@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class _Outcome:
    """What is known about a model before it is compared with the others.

    Attributes:
        config: The training settings.
        report: Scores on the validation text.
        size: Bytes the saved model takes on disk.
        errors: For each word of the validation text, whether the model got it wrong,
            packed into bits.
        path: Where the model is saved, as long as no other model is better.
    """

    config: models.TrainingConfig
    report: evaluation.EvaluationReport
    size: int
    errors: npt.NDArray[np.uint8]
    path: Path


def optimise(
    corpus_paths: Iterable[Path],
    validation_paths: Iterable[Path],
    output_path: Path,
    space: models.SearchSpace | None = None,
    *,
    config: models.TrainingConfig | None = None,
    tokenizer: tokenization.Tokenizer | None = None,
    limits: models.ResourceLimits | None = None,
) -> OptimisationReport:
    """Train and evaluate a model for every combination of settings.

    The models are deleted. The output directory receives the results of all trials as
    ``all.csv``, and a settings file for each choice, named ``1.json``, ``2.json`` and
    so on. Train the model you want with one of these files, then evaluate it on text
    that was used neither here nor for training.

    Args:
        corpus_paths: Text for training, as for `casewise.train`.
        validation_paths: Correctly cased text that is not part of the training text, in
            the same formats.
        output_path: Directory to create for the results.
        space: The values to try.
        config: The settings to improve on. They are always tried as well, and used for
            every setting without values in ``space``.
        tokenizer: Replacement for the default tokenizer.
        limits: Machine resources to use. Each worker holds one model in memory.

    Raises:
        CorpusError: If a text is not UTF-8 or the corpus has nothing to learn from.
        FileExistsError: If the output path exists.
        MissingDependencyError: If the ``train`` extra is not installed.
        ValueError: If the validation text has no words to compare.
    """
    baseline = config or models.TrainingConfig()
    tokenizer = tokenizer or tokenization.UnicodeTokenizer()
    limits = limits or models.ResourceLimits()
    validation_paths = list(validation_paths)
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists")

    configs = _list_configs(baseline, space or models.SearchSpace())
    _LOGGER.info("Comparing %d combinations of settings", len(configs))
    with tempfile.TemporaryDirectory(
        dir=limits.work_dir, prefix="casewise-"
    ) as directory:
        # Closing the generator deletes the counts, even if an evaluation fails.
        with contextlib.closing(
            _build_models(
                list(corpus_paths), configs, Path(directory), tokenizer, limits
            )
        ) as candidates:
            outcomes, front = _evaluate_models(
                candidates,
                len(configs),
                baseline,
                validation_paths=validation_paths,
                tokenizer=tokenizer,
                limits=limits,
            )
        lines = _read_speed_test(validation_paths, limits.block_size)
        _LOGGER.info("Measuring the speed of the best models")
        speeds = {
            outcome.config: _measure_speed(outcome.path, lines, tokenizer)
            for outcome in outcomes
            if outcome in front or outcome.config == baseline
        }

    report = _create_report(outcomes, front, speeds, baseline)
    _write_results(report, output_path, limits)
    _LOGGER.info("Saved the results to %s", output_path)
    return report


def list_varied_settings(trials: Iterable[Trial]) -> list[str]:
    """Return the names of the settings that are not the same in all trials."""
    settings = [trial.config.model_dump() for trial in trials]
    return [
        name
        for name in models.TrainingConfig.model_fields
        if len({values[name] for values in settings}) > 1
    ]


def _list_configs(
    baseline: models.TrainingConfig, space: models.SearchSpace
) -> list[models.TrainingConfig]:
    """Return the baseline and all combinations, sorted by the vocabulary they need."""
    values = {name: choices for name, choices in space if choices}
    combinations = [
        baseline.model_copy(update=dict(zip(values, combination, strict=True)))
        for combination in itertools.product(*values.values())
    ]
    distinct = dict.fromkeys(
        _reset_unused_settings(config, baseline) for config in combinations
    )
    return sorted(dict.fromkeys((baseline, *distinct)), key=_get_vocabulary_settings)


def _reset_unused_settings(
    config: models.TrainingConfig, baseline: models.TrainingConfig
) -> models.TrainingConfig:
    """Make combinations equal if they differ only in settings without effect."""
    if config.order > 1:
        return config
    return config.model_copy(
        update={
            "smoothing": baseline.smoothing,
            "min_ngram_count": baseline.min_ngram_count,
        }
    )


def _get_vocabulary_settings(config: models.TrainingConfig) -> tuple[int, int]:
    return config.min_word_count, config.max_vocabulary_size


def _build_models(
    corpus_paths: Sequence[Path],
    configs: Sequence[models.TrainingConfig],
    directory: Path,
    tokenizer: tokenization.Tokenizer,
    limits: models.ResourceLimits,
) -> Generator[_Candidate]:
    """Save one model after the other, in the order of the settings."""
    numbers = itertools.count()
    first = 1
    for vocabulary, group in itertools.groupby(configs, key=_get_vocabulary_settings):
        group_configs = list(group)
        last = first + len(group_configs) - 1
        _LOGGER.info(
            "Counting the text for min_word_count %d and max_vocabulary_size %d "
            "(combinations %d to %d)",
            *vocabulary,
            first,
            last,
        )
        first = last + 1
        longest = max(group_configs, key=lambda config: config.order)
        with training.count_corpus(
            corpus_paths, longest, tokenizer=tokenizer, limits=limits
        ) as counted_corpus:
            for config in group_configs:
                path = directory / f"{next(numbers)}.model"
                storage.save(training.build_model(counted_corpus, config), path)
                yield _Candidate(config=config, path=path)


def _evaluate_models(
    candidates: Iterable[_Candidate],
    total: int,
    baseline: models.TrainingConfig,
    *,
    validation_paths: Sequence[Path],
    tokenizer: tokenization.Tokenizer,
    limits: models.ResourceLimits,
) -> tuple[list[_Outcome], list[_Outcome]]:
    """Evaluate models in worker processes while others are still being built.

    Models that are no longer worth considering are deleted at once, so that only a few
    take up disk space at any time. The model with the baseline settings is kept.

    Returns:
        All outcomes, and those that no other outcome beats.
    """
    workers = parallel.count_workers(limits)
    outcomes: list[_Outcome] = []
    front: list[_Outcome] = []
    evaluate = functools.partial(
        _evaluate_model,
        validation_paths=validation_paths,
        tokenizer=tokenizer,
        block_size=limits.block_size,
    )
    with parallel.create_executor(workers) as executor:
        for outcome in parallel.map_in_order(
            executor, evaluate, candidates, buffer_size=workers
        ):
            outcomes.append(outcome)
            _LOGGER.info(
                "%d of %d: accuracy %.2f%%, %.1f MB",
                len(outcomes),
                total,
                100 * outcome.report.accuracy,
                outcome.size / 1e6,
            )
            new_front = _find_front((*front, outcome))
            for beaten in {*front, outcome}.difference(new_front):
                if beaten.config != baseline:
                    shutil.rmtree(beaten.path)
            front = new_front
    return outcomes, front


def _evaluate_model(
    candidate: _Candidate,
    *,
    validation_paths: Sequence[Path],
    tokenizer: tokenization.Tokenizer,
    block_size: int,
) -> _Outcome:
    model = truecaser.Truecaser.load(candidate.path, tokenizer)
    errors = array.array("B")

    def record_errors(
        comparisons: Iterable[evaluation.Comparison],
    ) -> Iterator[evaluation.Comparison]:
        for comparison in comparisons:
            errors.append(comparison.expected != comparison.predicted)
            yield comparison

    lines = corpus.read_lines(validation_paths, block_size)
    comparisons = evaluation.compare(model, lines, tokenizer)
    report = evaluation.summarize(record_errors(comparisons), model)
    return _Outcome(
        config=candidate.config,
        report=report,
        size=sum(file.stat().st_size for file in candidate.path.iterdir()),
        errors=np.packbits(np.frombuffer(errors, dtype=np.uint8)),
        path=candidate.path,
    )


def _find_front(outcomes: Iterable[_Outcome]) -> list[_Outcome]:
    """Return the outcomes that no other one beats, from the most to the least accurate.

    Of several outcomes with the same accuracy and size, only the first is returned.
    """
    front: list[_Outcome] = []
    for outcome in sorted(
        outcomes, key=lambda outcome: (-outcome.report.accuracy, outcome.size)
    ):
        if not front or outcome.size < front[-1].size:
            front.append(outcome)
    return front


def _is_chance(errors: npt.NDArray[np.uint8], best: npt.NDArray[np.uint8]) -> bool:
    """Tell whether two models differ by less than chance could explain.

    Only words that exactly one of the models got wrong can show a difference. If both
    models were equally good, each would get about half of these words wrong.
    """
    only_first = int(np.bitwise_count(errors & ~best).sum())
    only_best = int(np.bitwise_count(best & ~errors).sum())
    return abs(only_first - only_best) <= _CONFIDENCE_FACTOR * math.sqrt(
        only_first + only_best
    )


def _read_speed_test(paths: Sequence[Path], block_size: int) -> list[str]:
    lines = itertools.islice(corpus.read_lines(paths, block_size), _SPEED_TEST_LINES)
    return [line.lower() for line in lines]


def _measure_speed(
    path: Path, lines: Sequence[str], tokenizer: tokenization.Tokenizer
) -> float:
    """Return the words per second in the fastest of several rounds.

    Other programs can only slow a round down, so the fastest one is the most reliable.
    """
    words = sum(
        casing.classify(token) is not casing.CasingClass.CASELESS
        for line in lines
        for token in corpus.split_tokens(line, tokenizer)
    )
    model = truecaser.Truecaser.load(path, tokenizer)
    durations = []
    for _ in range(_SPEED_TEST_ROUNDS):
        start = time.perf_counter()
        for _ in model.truecase_lines(lines):
            pass
        durations.append(time.perf_counter() - start)
    return words / min(durations)


def _create_report(
    outcomes: Sequence[_Outcome],
    front: Sequence[_Outcome],
    speeds: dict[models.TrainingConfig, float],
    baseline: models.TrainingConfig,
) -> OptimisationReport:
    ranking = sorted(
        outcomes, key=lambda outcome: (-outcome.report.accuracy, outcome.size)
    )
    trials = {
        outcome.config: Trial(
            config=outcome.config,
            report=outcome.report,
            size=outcome.size,
            is_close_to_best=_is_chance(outcome.errors, ranking[0].errors),
            words_per_second=speeds.get(outcome.config),
        )
        for outcome in ranking
    }
    return OptimisationReport(
        choices=[trials[outcome.config] for outcome in front],
        baseline=trials[baseline],
        trials=list(trials.values()),
    )


def _write_results(
    report: OptimisationReport, output_path: Path, limits: models.ResourceLimits
) -> None:
    with storage.create_directory(output_path) as new_path:
        for number, choice in enumerate(report.choices, start=1):
            settings = {
                "training": choice.config.model_dump(mode="json"),
                "resources": limits.model_dump(mode="json"),
            }
            (new_path / f"{number}.json").write_text(
                json.dumps(settings, indent=2) + "\n", encoding="utf-8"
            )
        with (new_path / _ALL_RESULTS_FILE).open(
            "w", encoding="utf-8", newline=""
        ) as file:
            rows = [_to_row(trial, report.choices) for trial in report.trials]
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _to_row(trial: Trial, choices: Sequence[Trial]) -> dict[str, object]:
    return {
        "settings_file": f"{choices.index(trial) + 1}.json" if trial in choices else "",
        "accuracy": trial.report.accuracy,
        "is_close_to_best": trial.is_close_to_best,
        "unknown_accuracy": trial.report.unknown_accuracy,
        **{
            f"{casing_class}_f1": score.f1
            for casing_class, score in trial.report.class_scores.items()
        },
        "size_in_bytes": trial.size,
        "words_per_second": trial.words_per_second,
        **trial.config.model_dump(),
    }
