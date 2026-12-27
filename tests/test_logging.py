import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

import casewise
from casewise import config

PROJECT_CONFIG = Path(__file__).parents[1] / "config" / "logging.json"


@pytest.fixture(autouse=True)
def _restore_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Undo changes to the loggers, which the whole process shares."""
    monkeypatch.chdir(tmp_path)
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    library_logger = logging.getLogger("casewise")
    disabled = library_logger.disabled
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)
    # A configuration disables all existing loggers unless it says otherwise.
    library_logger.disabled = disabled


def test_project_file_shows_library_messages_on_standard_error(capsys: pytest.CaptureFixture[str]) -> None:
    config.configure_logging(PROJECT_CONFIG)

    logging.getLogger("casewise").error("visible")

    output = capsys.readouterr()
    assert "visible" in output.err
    # Standard output is reserved for truecased text.
    assert output.out == ""


def test_a_file_in_the_current_directory_is_not_read(tmp_path: Path) -> None:
    # A logging configuration can run code, and the directory may not be the user's.
    path = tmp_path / "config" / "logging.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"version": 1, "root": {"level": "ERROR"}}))

    config.configure_logging()

    assert logging.getLogger().level != logging.ERROR


def test_a_missing_explicit_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(casewise.ConfigurationError, match="no logging configuration"):
        config.configure_logging(tmp_path / "typo.json")


INVALID_FILES = [
    ("", "Expecting value"),
    ("[]", "logging configuration in"),
    ('{"root": {}}', "version"),
    ('{"version": 1, "root": {"level": "LOUD"}}', "root"),
]


@pytest.mark.parametrize(("content", "message"), INVALID_FILES)
def test_invalid_files_are_explained(tmp_path: Path, content: str, message: str) -> None:
    path = tmp_path / "logging.json"
    path.write_text(content)

    with pytest.raises(casewise.ConfigurationError, match=message):
        config.configure_logging(path)
