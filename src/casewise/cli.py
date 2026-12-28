"""Command line for preparing text and for training, applying and evaluating models."""

import dataclasses
import errno
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import click
from typing_extensions import override

from casewise import (
    casing,
    compatibility,
    config,
    constants,
    corpus,
    evaluation,
    exceptions,
    preparation,
    training,
    truecaser,
)

# `casewise.optimise` is the function, which hides the module of the same name.
from casewise.optimise import OptimisationReport, Trial, list_varied_settings, optimise

_INPUT_FILE: Final = click.Path(exists=True, dir_okay=False, path_type=Path)
_INPUT_DIRECTORY: Final = click.Path(exists=True, file_okay=False, path_type=Path)
_POSITIVE_INTEGER: Final = click.IntRange(min=1)
_SHARE: Final = click.FloatRange(min=0, max=1, max_open=True)

_workers_option: Final = click.option("--workers", type=_POSITIVE_INTEGER, metavar="N", help="Worker processes.")
_memory_limit_option: Final = click.option(
    "--memory-limit", metavar="SIZE", help="Memory for merging before using disk, such as 6GB."
)
_work_dir_option: Final = click.option("--work-dir", type=_INPUT_DIRECTORY, help="Directory for large temporary files.")


@dataclasses.dataclass(frozen=True)
class _ConfigurationPaths:
    """Files named before the command, or None for those that were not named.

    Attributes:
        settings: Settings file path, if provided.
        logging: Logging configuration path, if provided.
    """

    settings: Path | None
    logging: Path | None


class _CasewiseGroup(click.Group):
    """A command group that reports expected failures without a traceback."""

    @override
    def invoke(self, ctx: click.Context) -> object:
        try:
            return super().invoke(ctx)
        except (exceptions.CasewiseError, OSError, ValueError) as error:
            # Click ends quietly when the reader of a pipe, such as `head`, stops.
            if isinstance(error, OSError) and error.errno == errno.EPIPE:
                raise
            raise click.ClickException(str(error)) from error


@click.group(cls=_CasewiseGroup, context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--config",
    "settings_path",
    type=_INPUT_FILE,
    help=f"Settings file.  [default: {config.DEFAULT_CONFIG_PATH}, if it exists]",
)
@click.option(
    "--logging-config", "logging_path", type=_INPUT_FILE, help="Logging configuration. Only use files you trust."
)
@click.version_option(package_name="casewise")
@click.pass_context
def main(context: click.Context, settings_path: Path | None, logging_path: Path | None) -> None:
    """Train and use truecasing models.

    Args:
        context: Click context shared with the invoked command.
        settings_path: Optional settings file path.
        logging_path: Optional logging configuration path.
    """
    # Commands read these files themselves. This function also runs before the help of
    # a command, which must work even if a file is invalid.
    context.obj = _ConfigurationPaths(settings=settings_path, logging=logging_path)


@main.command("prepare")
@click.argument(
    "raw_paths",
    metavar="RAW...",
    nargs=-1,
    required=True,
    type=_INPUT_FILE,
    help="UTF-8 text with one sentence per line (plain or .gz).",
)
@click.option(
    "--output",
    "output_path",
    required=True,
    type=click.Path(path_type=Path),
    metavar="DIRECTORY",
    help="Directory to create for the prepared files.",
)
@click.option(
    "--validation-share",
    type=_SHARE,
    metavar="SHARE",
    help="Share of the sentences for comparing models, such as 0.05.",
)
@click.option(
    "--test-share", type=_SHARE, metavar="SHARE", help="Share of the sentences for the final evaluation, such as 0.05."
)
@_workers_option
@_memory_limit_option
@_work_dir_option
@click.pass_obj
def _prepare(
    configuration_paths: _ConfigurationPaths,
    *,
    raw_paths: tuple[Path, ...],
    output_path: Path,
    validation_share: float | None,
    test_share: float | None,
    workers: int | None,
    memory_limit: str | None,
    work_dir: Path | None,
) -> None:
    """Clean raw text and divide it for training and evaluation.

    Drops lines that casing cannot be learned from, removes duplicates and shuffles
    the rest. Options that also exist in the settings file replace the value given
    there.
    """
    settings = _configure(
        configuration_paths,
        preparation=_select_given(validation_share=validation_share, test_share=test_share),
        resources=_select_given(workers=workers, memory_limit=memory_limit, work_dir=work_dir),
    )
    report = preparation.prepare(raw_paths, output_path, settings.preparation, limits=settings.resources)
    click.echo(format_preparation_report(report))


@main.command("train")
@click.argument(
    "corpus_paths",
    metavar="CORPUS...",
    nargs=-1,
    required=True,
    type=_INPUT_FILE,
    help="UTF-8 text with one sentence per line (plain or .gz).",
)
@click.option(
    "--model",
    "model_path",
    required=True,
    type=click.Path(path_type=Path),
    metavar="DIRECTORY",
    help="Model to create.",
)
@click.option("--overwrite", is_flag=True, help="Replace an existing model.")
@click.option(
    "--order",
    type=click.IntRange(min=1, max=constants.MAX_ORDER),
    metavar="N",
    help=f"Longest n-gram: 1 for a unigram model, up to {constants.MAX_ORDER}.",
)
@click.option(
    "--min-word-count",
    type=_POSITIVE_INTEGER,
    metavar="N",
    help="Remember only the casing of rarer words, not their context.",
)
@click.option("--min-ngram-count", type=_POSITIVE_INTEGER, metavar="N", help="Drop rarer bigrams and trigrams.")
@_workers_option
@_memory_limit_option
@_work_dir_option
@click.pass_obj
def _train(
    configuration_paths: _ConfigurationPaths,
    *,
    corpus_paths: tuple[Path, ...],
    model_path: Path,
    overwrite: bool,
    order: int | None,
    min_word_count: int | None,
    min_ngram_count: int | None,
    workers: int | None,
    memory_limit: str | None,
    work_dir: Path | None,
) -> None:
    """Train a model from cased text.

    Options that also exist in the settings file replace the value given there.
    """
    settings = _configure(
        configuration_paths,
        training=_select_given(order=order, min_word_count=min_word_count, min_ngram_count=min_ngram_count),
        resources=_select_given(workers=workers, memory_limit=memory_limit, work_dir=work_dir),
    )
    training.train(corpus_paths, model_path, settings.training, limits=settings.resources, overwrite=overwrite)


@main.command("optimise")
@click.argument(
    "corpus_paths",
    metavar="CORPUS...",
    nargs=-1,
    required=True,
    type=_INPUT_FILE,
    help="Text for training, in the same formats as for `train`.",
)
@click.option(
    "--validation",
    "validation_paths",
    required=True,
    multiple=True,
    type=_INPUT_FILE,
    help="Text for comparing the models. Repeat the option for several files.",
)
@click.option(
    "--output",
    "output_path",
    required=True,
    type=click.Path(path_type=Path),
    metavar="DIRECTORY",
    help="Directory to create for the results.",
)
@_workers_option
@_memory_limit_option
@_work_dir_option
@click.pass_obj
def _optimise(
    configuration_paths: _ConfigurationPaths,
    *,
    corpus_paths: tuple[Path, ...],
    validation_paths: tuple[Path, ...],
    output_path: Path,
    workers: int | None,
    memory_limit: str | None,
    work_dir: Path | None,
) -> None:
    """Compare training settings and show the best ones.

    Trains and evaluates a model for every combination of the values in the section
    `optimisation` of the settings file.
    """
    settings = _configure(
        configuration_paths, resources=_select_given(workers=workers, memory_limit=memory_limit, work_dir=work_dir)
    )
    report = optimise(
        corpus_paths,
        validation_paths,
        output_path,
        settings.optimisation,
        config=settings.training,
        limits=settings.resources,
    )
    click.echo(format_optimisation_report(report))


@main.command("apply")
@click.option("--model", "model_path", required=True, type=_INPUT_DIRECTORY, help="Model to use.")
@click.option(
    "--capitalize-first/--no-capitalize-first",
    default=None,
    help="Start every line with a capital, or do not. Replaces the settings file.",
)
@click.pass_obj
def _apply(configuration_paths: _ConfigurationPaths, *, model_path: Path, capitalize_first: bool | None) -> None:
    """Restore the casing of standard input, line by line."""
    settings = _configure(configuration_paths, inference=_select_given(capitalize_first=capitalize_first))
    model = truecaser.Truecaser.load(model_path)
    # Reading bytes keeps line endings, whatever the platform and locale.
    lines = (line.decode("utf-8") for line in sys.stdin.buffer)
    truecased = model.truecase_lines(
        lines, capitalize_first=settings.inference.capitalize_first, lines_per_batch=settings.inference.lines_per_batch
    )
    for batch in compatibility.batched(truecased, settings.inference.lines_per_batch):
        sys.stdout.buffer.writelines(line.encode("utf-8") for line in batch)
        sys.stdout.buffer.flush()


@main.command("evaluate")
@click.argument(
    "reference_paths",
    metavar="REFERENCE...",
    nargs=-1,
    required=True,
    type=_INPUT_FILE,
    help="Text that was not used for training, in the same formats.",
)
@click.option("--model", "model_path", required=True, type=_INPUT_DIRECTORY, help="Model to evaluate.")
@click.pass_obj
def _evaluate(configuration_paths: _ConfigurationPaths, *, reference_paths: tuple[Path, ...], model_path: Path) -> None:
    """Measure accuracy on correctly cased text."""
    settings = _configure(configuration_paths)
    model = truecaser.Truecaser.load(model_path)
    report = evaluation.evaluate(
        model,
        corpus.read_lines(reference_paths, settings.resources.block_size),
        lines_per_batch=settings.inference.lines_per_batch,
    )
    click.echo(format_report(report))


def _configure(paths: _ConfigurationPaths, **overrides: dict[str, object]) -> config.Settings:
    """Set up logging and return the settings, with overrides by section."""
    settings = config.load_settings(paths.settings, overrides)
    config.configure_logging(paths.logging)
    return settings


def _select_given(**options: object) -> dict[str, object]:
    """Return the options that were used, so that others keep their configured value."""
    return {name: value for name, value in options.items() if value is not None}


def format_preparation_report(report: preparation.PreparationReport) -> str:
    """Lay out a preparation report as text.

    Args:
        report: Counts of lines kept and discarded during preparation.

    Returns:
        Formatted report.
    """
    return "\n".join(
        (
            f"Lines read            {report.lines}",
            f"Empty                 {report.empty}",
            f"Without letters       {report.without_letters}",
            f"All in capitals       {report.upper_case}",
            f"Duplicates            {report.duplicates}",
            "",
            f"Training sentences    {report.training}",
            f"Validation sentences  {report.validation}",
            f"Test sentences        {report.test}",
        )
    )


def format_optimisation_report(report: OptimisationReport) -> str:
    """Lay out the choices of an optimisation report as a table.

    Args:
        report: Trials and choices produced by optimisation.

    Returns:
        Formatted table and explanation.
    """
    names = list_varied_settings(report.trials)
    rows = [_format_trial(str(number), trial, names) for number, trial in enumerate(report.choices, start=1)]
    rows.append(_format_trial("now", report.baseline, names))
    headings = ["#", "accuracy", "size", "words/s", *names]
    return "\n".join(
        (
            *_format_table(headings, rows),
            "",
            f"Compared {len(report.trials)} models. The numbered ones are the most",
            "accurate for their size.",
            "*    Differs from the most accurate model by no more than chance",
            "now  Your current settings",
        )
    )


def _format_trial(label: str, trial: Trial, setting_names: Sequence[str]) -> list[str]:
    mark = "*" if trial.is_close_to_best else " "
    speed = trial.words_per_second
    settings = trial.config.model_dump()
    return [
        label,
        f"{trial.report.accuracy:.3%}{mark}",
        f"{trial.size / 1e6:.1f} MB",
        "" if speed is None else f"{speed:.0f}",
        *(
            f"{settings[name]:g}" if isinstance(settings[name], float) else str(settings[name])
            for name in setting_names
        ),
    ]


def _format_table(headings: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Align the columns of a table to the right.

    The words of a heading go on lines of their own, because the names of settings are
    much longer than their values.
    """
    words = [heading.split("_") for heading in headings]
    height = max(map(len, words))
    padded = [[""] * (height - len(column)) + column for column in words]
    lines = [*zip(*padded, strict=True), *rows]
    widths = [max(map(len, column)) for column in zip(*lines, strict=True)]
    return ["  ".join(cell.rjust(width) for cell, width in zip(line, widths, strict=True)) for line in lines]


def format_report(report: evaluation.EvaluationReport) -> str:
    """Lay out an evaluation report as text.

    Args:
        report: Evaluation scores to display.

    Returns:
        Formatted report.
    """
    unknown = "none" if report.unknown_accuracy is None else f"{report.unknown_accuracy:.2%} of {report.unknown_words}"
    lines = [
        f"Words compared        {report.words}",
        f"Accuracy              {report.accuracy:.2%}",
        f"All lower case        {report.lowercase_accuracy:.2%}",
        f"Unknown words         {unknown}",
        "",
        "Class   Precision  Recall      F1    Words",
    ]
    for casing_class in casing.CasingClass:
        score = report.class_scores.get(casing_class)
        if score is not None:
            lines.append(
                f"{casing_class:<7} {score.precision:>9.2%} {score.recall:>7.2%} {score.f1:>7.2%} {score.support:>8}"
            )
    return "\n".join(lines)
