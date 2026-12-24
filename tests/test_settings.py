import json
from pathlib import Path

import pytest

import casewise
from casewise import config

PROJECT_CONFIG = Path(__file__).parents[1] / config.DEFAULT_CONFIG_PATH


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the project's own settings file out of the tests."""
    monkeypatch.chdir(tmp_path)


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_project_file_is_valid_and_lists_every_setting() -> None:
    # Values may be edited freely; a missing name would hide a setting from users.
    content = json.loads(PROJECT_CONFIG.read_text(encoding="utf-8"))
    defaults = casewise.Settings().model_dump()

    casewise.load_settings(PROJECT_CONFIG)

    assert {name: set(section) for name, section in content.items()} == {
        name: set(section) for name, section in defaults.items()
    }


def test_sources_are_combined_by_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = {"order": 1, "min_word_count": 5, "min_ngram_count": 6}
    path = _write(tmp_path / "settings.json", json.dumps({"training": file}))
    monkeypatch.setenv("CASEWISE_TRAINING__ORDER", "2")
    monkeypatch.setenv("CASEWISE_TRAINING__MIN_WORD_COUNT", "7")

    training = casewise.load_settings(path, {"training": {"order": 3}}).training

    assert training.order == 3  # The override wins over everything.
    assert training.min_word_count == 7  # The environment wins over the file.
    assert training.min_ngram_count == 6  # The file wins over the default.
    assert training.max_candidates == 4  # The default fills the rest.


def test_default_file_is_read_from_the_current_directory(tmp_path: Path) -> None:
    _write(tmp_path / "config" / "config.json", '{"resources": {"workers": 2}}')

    assert casewise.load_settings().resources.workers == 2


def test_defaults_apply_without_a_file() -> None:
    assert casewise.load_settings().training == casewise.TrainingConfig()


def test_a_missing_explicit_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(casewise.ConfigurationError, match="no settings file at"):
        casewise.load_settings(tmp_path / "typo.json")


INVALID_FILES = [
    ('{"training": {"order": 4}}', r"training\.order: .*less than or equal to 3"),
    ('{"training": {"ordr": 2}}', r"training\.ordr: Extra inputs"),
    ('{"trainig": {}}', r"trainig: Extra inputs"),
    ('{"training": ', r"settings\.json\): .*Expecting value: line 1"),
]


@pytest.mark.parametrize(("content", "message"), INVALID_FILES)
def test_invalid_files_are_explained(
    tmp_path: Path, content: str, message: str
) -> None:
    path = _write(tmp_path / "settings.json", content)

    with pytest.raises(casewise.ConfigurationError, match=message):
        casewise.load_settings(path)
