import errno
import gzip
import importlib.metadata
import json
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from click import testing

from casewise import cli, truecaser
from tests import conftest

TEXT = "\n".join(conftest.CONTEXT_CORPUS * conftest.REPETITIONS).encode()
FORMATS: list[tuple[str, Callable[[bytes], bytes]]] = [("corpus.txt", bytes), ("corpus.txt.gz", gzip.compress)]


@pytest.fixture(autouse=True)
def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Work away from the settings file of the project, next to a small corpus."""
    monkeypatch.chdir(tmp_path)
    Path("corpus.txt").write_bytes(TEXT)


def run(*arguments: str, stdin: bytes | None = None) -> testing.Result:
    """Run the command line. Unexpected exceptions fail the test directly."""
    runner = testing.CliRunner(catch_exceptions=False)
    return runner.invoke(cli.main, arguments, input=stdin)


@pytest.mark.parametrize(("name", "compress"), FORMATS)
def test_train_apply_and_evaluate(name: str, compress: Callable[[bytes], bytes]) -> None:
    Path(name).write_bytes(compress(TEXT))

    trained = run("train", name, "--model=model", "--workers=1")
    # Windows line endings and a missing final line break must survive.
    applied = run("apply", "--model=model", stdin=b"IN NEW YORK\r\nnew  car")
    evaluated = run("evaluate", name, "--model=model")

    assert trained.exit_code == 0
    assert applied.exit_code == 0
    assert applied.stdout_bytes == b"in New York\r\nnew  car"
    assert evaluated.exit_code == 0
    assert "Accuracy              100.00%" in evaluated.stdout


def test_prepared_files_can_be_used_for_training_and_evaluation() -> None:
    Path("raw.txt").write_text("\n".join(f"we saw New York {number} times" for number in range(40)), encoding="utf-8")

    prepared = run("prepare", "raw.txt", "--output=data", "--test-share=0.1", "--workers=1")
    trained = run("train", "data/train.txt.gz", "--model=model", "--workers=1")
    evaluated = run("evaluate", "data/test.txt.gz", "--model=model")

    assert prepared.exit_code == 0
    assert prepared.stdout == (
        "Lines read            40\n"
        "Empty                 0\n"
        "Without letters       0\n"
        "All in capitals       0\n"
        "Duplicates            0\n"
        "\n"
        "Training sentences    34\n"
        "Validation sentences  2\n"
        "Test sentences        4\n"
    )
    assert trained.exit_code == 0
    assert evaluated.exit_code == 0
    assert "Accuracy              100.00%" in evaluated.stdout


def test_optimise_shows_choices_that_can_be_trained() -> None:
    Path("settings.json").write_text(
        '{"optimisation": {"order": [1, 3], "smoothing": [], "min_word_count": [1], '
        '"min_ngram_count": [], "min_candidate_share": []}}'
    )

    optimised = run(
        "--config=settings.json", "optimise", "corpus.txt", "--validation=corpus.txt", "--output=results", "--workers=1"
    )
    trained = run("--config=results/1.json", "train", "corpus.txt", "--model=model")

    assert optimised.exit_code == 0
    lines = optimised.stdout.splitlines()
    assert lines[2].split() == ["#", "accuracy", "size", "words/s", "order", "count"]
    assert lines[3].split()[:2] == ["1", "100.000%*"]
    assert "Compared 3 models." in optimised.stdout
    assert trained.exit_code == 0


def test_errors_are_short_and_set_the_exit_status() -> None:
    Path("damaged").mkdir()

    result = run("apply", "--model=damaged")

    assert result.exit_code == 1
    assert result.stderr.startswith("Error: Cannot load a model")
    assert "Traceback" not in result.stderr
    # Standard output is reserved for truecased text.
    assert result.stdout == ""


def test_input_that_is_not_utf8_is_reported() -> None:
    run("train", "corpus.txt", "--model=model", "--workers=1")

    result = run("apply", "--model=model", stdin=b"caf\xe9\n")

    assert result.exit_code == 1
    assert result.stderr.startswith("Error: 'utf-8' codec can't decode")


def test_apply_passes_on_each_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A program that sends a line and waits for the answer must not wait forever."""
    run("train", "corpus.txt", "--model=model", "--workers=1")
    output_path = Path("output.txt")
    answers: list[bytes] = []

    def send_lines() -> Iterator[bytes]:
        for line in (b"IN NEW YORK\n", b"NEW CAR\n"):
            yield line
            answers.append(output_path.read_bytes())

    monkeypatch.setenv("CASEWISE_INFERENCE__LINES_PER_BATCH", "1")
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(buffer=send_lines()))
    # Unlike the output that pytest captures, a file has a buffer.
    with output_path.open("w", encoding="utf-8") as output:
        monkeypatch.setattr(sys, "stdout", output)
        cli.main(["apply", "--model=model"], standalone_mode=False)

    assert answers == [b"in New York\n", b"in New York\nnew car\n"]


def test_a_reader_that_stops_early_is_not_an_error_message(monkeypatch: pytest.MonkeyPatch) -> None:
    # As in `casewise apply ... | head`.
    run("train", "corpus.txt", "--model=model", "--workers=1")

    def break_pipe(*_: object, **__: object) -> Iterator[str]:
        raise BrokenPipeError(errno.EPIPE, "Broken pipe")

    monkeypatch.setattr(truecaser.Truecaser, "truecase_lines", break_pipe)

    result = run("apply", "--model=model", stdin=b"my car\n")

    assert result.exit_code == 1
    assert result.stderr == ""


def test_command_line_replaces_the_settings_file() -> None:
    Path("settings.json").write_text('{"training": {"order": 2, "max_candidates": 3}, "resources": {"workers": 1}}')

    result = run("--config=settings.json", "train", "corpus.txt", "--model=model", "--order=1")

    saved = json.loads(Path("model/metadata.json").read_text())
    assert result.exit_code == 0
    assert saved["config"]["order"] == 1
    assert saved["config"]["max_candidates"] == 3


CAPITALIZE_FIRST_CASES = [([], b"My car"), (["--capitalize-first"], b"My car"), (["--no-capitalize-first"], b"my car")]


@pytest.mark.parametrize(("options", "expected"), CAPITALIZE_FIRST_CASES)
def test_an_unused_flag_keeps_the_value_from_the_settings_file(options: list[str], expected: bytes) -> None:
    Path("settings.json").write_text('{"inference": {"capitalize_first": true}}')
    run("train", "corpus.txt", "--model=model", "--workers=1")

    result = run("--config=settings.json", "apply", "--model=model", *options, stdin=b"my car")

    assert result.stdout_bytes == expected


USAGE_ERRORS = [
    ([], "Usage: "),
    (["train", "--model=model"], "Missing argument 'CORPUS...'"),
    (["train", "corpus.txt"], "Missing option '--model'"),
    (["train", "typo.txt", "--model=model"], "File 'typo.txt' does not exist"),
    (["train", "corpus.txt", "--model=model", "--order=4"], "'--order': 4 is not in"),
    (["train", "corpus.txt", "--model=model", "--workers=0"], "'--workers': 0 is not"),
    (["prepare", "corpus.txt"], "Missing option '--output'"),
    (["prepare", "corpus.txt", "--output=x", "--test-share=1"], "1.0 is not in the"),
    (["optimise", "corpus.txt", "--output=x"], "Missing option '--validation'"),
    (["apply", "--model=typo"], "Directory 'typo' does not exist"),
    (["--config=typo.json", "apply", "--model=."], "File 'typo.json' does not exist"),
]


@pytest.mark.parametrize(("arguments", "message"), USAGE_ERRORS)
def test_wrong_usage_is_explained_before_any_work_starts(arguments: list[str], message: str) -> None:
    result = run(*arguments)

    assert result.exit_code == 2
    assert message in result.stderr
    assert not Path("model").exists()


@pytest.mark.parametrize("command", ["prepare", "train", "optimise", "apply", "evaluate"])
@pytest.mark.parametrize("help_option", ["-h", "--help"])
def test_help_works_even_if_the_settings_file_is_invalid(command: str, help_option: str) -> None:
    Path("config").mkdir()
    Path("config/config.json").write_text("not JSON")

    result = run(command, help_option)

    assert result.exit_code == 0
    assert result.stdout.startswith(f"Usage: main {command}")


def test_version_is_the_one_of_the_installed_package() -> None:
    result = run("--version")

    installed = importlib.metadata.version("casewise")
    assert result.exit_code == 0
    assert result.stdout == f"main, version {installed}\n"
