"""Compare casewise with other truecasers on public sentences from Tatoeba.

Each language is divided once: 85% of the sentences are for training, 5% for choosing
settings and 10% for testing. Every tool receives the same lower-cased test sentences
and is scored on the same words. See the README in this directory for the commands.
"""

import argparse
import bz2
import csv
import dataclasses
import functools
import importlib
import itertools
import logging
import math
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final

import regex

import casewise
from casewise import casing, corpus, evaluation, parallel, tokenization

_LOGGER: Final = logging.getLogger("compare_truecasers")
_VALIDATION_SHARE: Final = 0.05
_TEST_SHARE: Final = 0.1
_CORENLP_LANGUAGE: Final = "eng"
_CORENLP_INPUT: Final = "input.txt"
_SPEED_LINES: Final = 20_000
_SPEED_ROUNDS: Final = 3
_TOKENS_PER_TASK: Final = 5_000
# A difference counts if chance alone would exceed it in fewer than 5% of all cases.
_CONFIDENCE_FACTOR: Final = 1.96

_LETTER: Final = regex.compile(r"\p{L}")

# Tatoeba uses three letters for a language, and the Moses tokenizer two.
_MOSES_CODES: Final[Mapping[str, str]] = {
    "bul": "bg",
    "ces": "cs",
    "dan": "da",
    "deu": "de",
    "ell": "el",
    "eng": "en",
    "est": "et",
    "fin": "fi",
    "fra": "fr",
    "gle": "ga",
    "hrv": "hr",
    "hun": "hu",
    "ita": "it",
    "lit": "lt",
    "lvs": "lv",
    "mlt": "mt",
    "nld": "nl",
    "pol": "pl",
    "por": "pt",
    "ron": "ro",
    "slk": "sk",
    "slv": "sl",
    "spa": "es",
    "swe": "sv",
}

_CASEWISE_SETTINGS: Final[Mapping[str, casewise.TrainingConfig]] = {
    "casewise, single words": casewise.TrainingConfig(order=1),
    "casewise": casewise.TrainingConfig(),
}


@dataclasses.dataclass(frozen=True, kw_only=True)
class Tool:
    """A truecaser that is ready to be tested.

    Attributes:
        name: Name in the results.
        truecaser: Restores the casing of lines.
        training_seconds: Time to train it, or None if it was not trained here.
        size: Bytes the saved model takes, or None if it was not trained here.
        settings: Settings that differ from the defaults of the tool.
    """

    name: str
    truecaser: evaluation.LineTruecaser
    training_seconds: float | None = None
    size: int | None = None
    settings: str = ""


@dataclasses.dataclass(frozen=True, kw_only=True)
class Result:
    """The scores of one tool for one language.

    Attributes:
        language: Language code used by Tatoeba.
        tool: Name of the tool.
        training_sentences: Sentences available for training.
        words: Test words compared.
        errors: Test words with the wrong casing.
        accuracy: Share of words with the right casing.
        differs_from_sacremoses: Whether the difference is larger than chance explains,
            or None if there is nothing to compare with.
        size: See `Tool`.
        settings: See `Tool`.
        training_seconds: See `Tool`. None if the time was not measured.
        words_per_second: Speed on one processor core, or None if it was not measured.
    """

    language: str
    tool: str
    training_sentences: int
    words: int
    errors: int
    accuracy: float
    differs_from_sacremoses: bool | None
    size: int | None
    settings: str
    training_seconds: float | None
    words_per_second: float | None


class Unchanged:
    """Leaves lower-cased text as it is, which is what any tool must beat."""

    def truecase_lines(self, lines: Iterable[str], *, lines_per_batch: int = 1) -> Iterator[str]:
        """Return the lines unchanged.

        Args:
            lines: Lower-cased lines.
            lines_per_batch: Ignored, because nothing is computed.

        Yields:
            Each line as it was given.
        """
        yield from lines


class Moses:
    """The truecaser of sacremoses, with its own tokenizer and default options."""

    def __init__(self, language_code: str) -> None:
        """Create a truecaser that still has to be trained.

        Args:
            language_code: Language of the text, which decides how sacremoses divides it
                into tokens.
        """
        # sacremoses is not a dependency of this project and has no type information.
        module = importlib.import_module("sacremoses")
        self._tokenizer = module.MosesTokenizer(lang=language_code)
        self._truecaser = module.MosesTruecaser()

    def train(self, lines: Iterable[str], model_path: Path, workers: int) -> None:
        """Count the casings of all words and save the model.

        Args:
            lines: Correctly cased sentences.
            model_path: File to save the model to.
            workers: Number of processes that divide the lines into tokens.
        """
        with parallel.create_executor(workers) as executor:
            tokens = executor.map(self._tokenizer.tokenize, lines, chunksize=_TOKENS_PER_TASK)
            self._truecaser.train(tokens, save_to=str(model_path))

    def truecase_lines(self, lines: Iterable[str], *, lines_per_batch: int = 1) -> Iterator[str]:
        """Restore one line after the other.

        Args:
            lines: Lower-cased lines.
            lines_per_batch: Ignored, because sacremoses has no batches.

        Yields:
            Each line with its casing restored and its spaces unchanged.
        """
        for line in lines:
            # Tokens are escaped for the truecaser, so that `<` does not start a tag.
            escaped = self._tokenizer.tokenize(line)
            tokens = self._tokenizer.tokenize(line, escape=False)
            cased = self._truecaser.truecase(" ".join(escaped))
            yield copy_casing(
                line, (token if "&" in result else result for token, result in zip(tokens, cased, strict=True))
            )


class SavedOutput:
    """Tokens that another program restored earlier, in the CoNLL format.

    Each token is on its own line, after its number and a tab. An empty line ends a
    sentence.
    """

    def __init__(self, path: Path) -> None:
        """Remember where the output is.

        Args:
            path: File with the output of the other tool.
        """
        self._path = path

    def truecase_lines(self, lines: Iterable[str], *, lines_per_batch: int = 1) -> Iterator[str]:
        """Return the saved result for each line. The lines must be the same.

        Args:
            lines: The lines that the other tool received, in the same order.
            lines_per_batch: Ignored, because the results already exist.

        Yields:
            Each line with the casing of the saved result.
        """
        with self._path.open(encoding="utf-8") as file:
            for line, sentence in zip(lines, _read_sentences(file), strict=True):
                yield copy_casing(line, sentence)


def _read_sentences(file: Iterable[str]) -> Iterator[list[str]]:
    for has_tokens, rows in itertools.groupby(file, key=lambda row: row != "\n"):
        if has_tokens:
            yield [row.rstrip("\n").split("\t")[1] for row in rows]


def copy_casing(line: str, tokens: Iterable[str]) -> str:
    """Write cased tokens into the line they come from, which keeps its spaces.

    A token with letters that is not in the rest of the line causes a `ValueError`.

    Args:
        line: The lower-cased line.
        tokens: The cased tokens of the line, in order.

    Returns:
        The line with the casing of the tokens.
    """
    parts = []
    position = 0
    # Tokenizers may rewrite other tokens, for example `½` as `1/2`.
    for token in filter(_LETTER.search, tokens):
        start = line.index(token.lower(), position)
        parts += [line[position:start], token]
        position = start + len(token.lower())
    return "".join([*parts, line[position:]])


def main() -> None:
    """Read the arguments, then compare the tools for every language."""
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("exports", nargs="+", type=Path, help="files such as eng_sentences.tsv.bz2")
    parser.add_argument("--output", type=Path, required=True, help="directory for texts and models")
    parser.add_argument("--results", type=Path, default=Path("results.csv"), help="file to write")
    parser.add_argument("--split-only", action="store_true", help="only divide the texts")
    parser.add_argument(
        "--timing", action="store_true", help="also measure the speed, which needs an otherwise idle computer"
    )
    parser.add_argument("--workers", type=int, help="processes for training")
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    limits = casewise.ResourceLimits(workers=options.workers)

    results: list[Result] = []
    for export_path in options.exports:
        language = export_path.name.partition("_")[0]
        directory = options.output / language
        if not directory.exists():
            divide(export_path, directory, limits)
        if not options.split_only:
            results += compare_tools(language, directory, limits)
            if not options.timing:
                results = [_remove_timing(result) for result in results]
            write_results(results, options.results)


def divide(export_path: Path, directory: Path, limits: casewise.ResourceLimits) -> None:
    """Create the training and test text of one language.

    Args:
        export_path: Compressed export with the sentences of the language.
        directory: Directory to create for the texts.
        limits: Machine resources to use.
    """
    directory.mkdir(parents=True)
    raw_path = directory / "raw.txt"
    with (
        bz2.open(export_path, "rt", encoding="utf-8", newline="\n") as export,
        raw_path.open("w", encoding="utf-8", newline="\n") as raw,
    ):
        # Each line holds a number, the language and the sentence, separated by tabs.
        raw.writelines(line.split("\t", maxsplit=2)[2] for line in export)
    casewise.prepare(
        [raw_path],
        directory / "data",
        casewise.PreparationConfig(validation_share=_VALIDATION_SHARE, test_share=_TEST_SHARE),
        limits=limits,
    )
    test_lines = corpus.read_lines([directory / "data" / "test.txt.gz"])
    recorder = _Recorder()
    # Consuming the comparison sends every test line through the recorder.
    for _ in evaluation.compare(recorder, filter(None, test_lines), tokenization.UnicodeTokenizer()):
        pass
    (directory / _CORENLP_INPUT).write_text(
        "".join(f"{line}\n" for line in recorder.lines), encoding="utf-8", newline="\n"
    )


class _Recorder(Unchanged):
    """Remembers what a tool receives, for programs that have to run separately."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def truecase_lines(self, lines: Iterable[str], *, lines_per_batch: int = 1) -> Iterator[str]:
        for line in lines:
            self.lines.append(line)
            yield line


def compare_tools(language: str, directory: Path, limits: casewise.ResourceLimits) -> list[Result]:
    """Train and test all tools for one language.

    Args:
        language: Language of the texts.
        directory: Directory created by `divide`.
        limits: Machine resources to use for training.

    Returns:
        One result for each tool, in the order of testing.
    """
    training_path = directory / "data" / "train.txt.gz"
    training_sentences = sum(bool(line) for line in corpus.read_lines([training_path]))
    references = list(filter(None, corpus.read_lines([directory / "data" / "test.txt.gz"])))
    inputs = (directory / _CORENLP_INPUT).read_text(encoding="utf-8").split("\n")[:-1]

    results = []
    moses_hits: Sequence[bool] | None = None
    for create_tool in _list_tools(language, directory, training_path, limits):
        tool = create_tool()
        hits = [
            expected == predicted
            for expected, predicted in evaluation.compare(tool.truecaser, references, tokenization.UnicodeTokenizer())
        ]
        if isinstance(tool.truecaser, Moses):
            moses_hits = hits
        result = Result(
            language=language,
            tool=tool.name,
            training_sentences=training_sentences,
            words=len(hits),
            errors=hits.count(False),
            accuracy=hits.count(True) / len(hits),
            differs_from_sacremoses=(None if moses_hits is None else _differ(hits, moses_hits)),
            size=tool.size,
            settings=tool.settings,
            training_seconds=tool.training_seconds,
            words_per_second=(
                None
                if isinstance(tool.truecaser, Unchanged | SavedOutput)
                else measure_speed(tool.truecaser, inputs[:_SPEED_LINES])
            ),
        )
        _LOGGER.info("%s", result)
        results.append(result)
    return results


def _remove_timing(result: Result) -> Result:
    return dataclasses.replace(result, training_seconds=None, words_per_second=None)


def _list_tools(
    language: str, directory: Path, training_path: Path, limits: casewise.ResourceLimits
) -> Iterator[Callable[[], Tool]]:
    yield lambda: Tool(name="all lower case", truecaser=Unchanged())
    yield functools.partial(_train_moses, _MOSES_CODES[language], directory, training_path, limits)
    output_path = directory / f"{_CORENLP_INPUT}.conll"
    if language == _CORENLP_LANGUAGE and output_path.exists():
        yield lambda: Tool(name="CoreNLP", truecaser=SavedOutput(output_path))
    for name, config in _CASEWISE_SETTINGS.items():
        yield functools.partial(_train_casewise, name, config, directory, training_path, limits)
    yield functools.partial(_optimise_casewise, directory, training_path, limits)


def _optimise_casewise(directory: Path, training_path: Path, limits: casewise.ResourceLimits) -> Tool:
    """Train with the best settings for the validation text.

    The default settings are kept unless others are clearly better. A lead that chance
    can explain often turns around on other text.
    """
    with tempfile.TemporaryDirectory() as results_directory:
        report = casewise.optimise(
            [training_path],
            [directory / "data" / "validation.txt.gz"],
            Path(results_directory) / "results",
            limits=limits,
        )
    best = report.baseline if report.baseline.is_close_to_best else report.choices[0]
    return _train_casewise("casewise, optimised", best.config, directory, training_path, limits)


def _train_moses(language_code: str, directory: Path, training_path: Path, limits: casewise.ResourceLimits) -> Tool:
    model_path = directory / "sacremoses.txt"
    moses = Moses(language_code)
    started = time.perf_counter()
    moses.train(corpus.read_lines([training_path]), model_path, parallel.count_workers(limits))
    return Tool(
        name="sacremoses",
        truecaser=moses,
        training_seconds=time.perf_counter() - started,
        size=model_path.stat().st_size,
    )


def _train_casewise(
    name: str, config: casewise.TrainingConfig, directory: Path, training_path: Path, limits: casewise.ResourceLimits
) -> Tool:
    model_path = directory / f"{name}.model"
    started = time.perf_counter()
    casewise.train([training_path], model_path, config, limits=limits, overwrite=True)
    training_seconds = time.perf_counter() - started
    return Tool(
        name=name,
        truecaser=casewise.Truecaser.load(model_path),
        training_seconds=training_seconds,
        size=sum(path.stat().st_size for path in model_path.iterdir()),
        settings=" ".join(f"{name}={value}" for name, value in config.model_dump(exclude_defaults=True).items()),
    )


def _differ(first: Sequence[bool], second: Sequence[bool]) -> bool:
    """Tell whether two tools differ by more than chance explains.

    Only words that exactly one tool gets right can show a difference. If both were
    equally good, each would get about half of these right.
    """
    only_first = sum(one and not other for one, other in zip(first, second, strict=True))
    only_second = sum(other and not one for one, other in zip(first, second, strict=True))
    return abs(only_first - only_second) > _CONFIDENCE_FACTOR * math.sqrt(only_first + only_second)


def measure_speed(truecaser: evaluation.LineTruecaser, lines: Sequence[str]) -> float:
    """Return the words per second in the fastest of several rounds.

    Other programs can only slow a round down, so the fastest one is the most reliable.

    Args:
        truecaser: The tool to measure.
        lines: Lower-cased lines to restore in every round.

    Returns:
        The speed, not counting tokens without cased letters as words.
    """
    words = sum(
        casing.classify(token) is not casing.CasingClass.CASELESS
        for line in lines
        for token in corpus.split_tokens(line, tokenization.UnicodeTokenizer())
    )
    durations = []
    for _ in range(_SPEED_ROUNDS):
        started = time.perf_counter()
        for _ in truecaser.truecase_lines(lines):
            pass
        durations.append(time.perf_counter() - started)
    return words / min(durations)


def write_results(results: Sequence[Result], path: Path) -> None:
    """Write one row for each language and tool.

    Args:
        results: The results of all languages and tools.
        path: CSV file to write.
    """
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, [field.name for field in dataclasses.fields(Result)])
        writer.writeheader()
        writer.writerows(map(dataclasses.asdict, results))


if __name__ == "__main__":
    main()
