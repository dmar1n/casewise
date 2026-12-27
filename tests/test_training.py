import concurrent.futures
import datetime
import importlib.metadata
import json
import multiprocessing
import sys
from collections.abc import Iterable
from pathlib import Path

import pytest

import casewise
from casewise import training
from tests import conftest

LIMITS = casewise.ResourceLimits(workers=1)
TRAINING_DATE = datetime.date(2026, 1, 31)


class WhitespaceTokenizer:
    """Minimal custom tokenizer."""

    name = "whitespace"

    def find_spans(self, text: str) -> Iterable[tuple[int, int]]:
        position = 0
        for word in text.split():
            start = text.index(word, position)
            position = start + len(word)
            yield start, position


@pytest.fixture
def corpus_path(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.txt"
    sentences = conftest.CONTEXT_CORPUS * conftest.REPETITIONS
    path.write_text("\n".join(sentences), encoding="utf-8")
    return path


@pytest.fixture
def fixed_date(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "current_date", lambda: TRAINING_DATE)


def _read_files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


@pytest.mark.usefixtures("fixed_date")
def test_workers_and_block_size_do_not_change_the_model(tmp_path: Path, corpus_path: Path) -> None:
    parallel = casewise.ResourceLimits(workers=3, block_size=50)

    casewise.train([corpus_path], tmp_path / "one", limits=LIMITS)
    casewise.train([corpus_path], tmp_path / "many", limits=parallel)

    assert _read_files(tmp_path / "one") == _read_files(tmp_path / "many")


TEXTS_WITHOUT_LEARNABLE_WORDS = ["ANNUAL REPORT", "2024 2025", "\n"]


@pytest.mark.usefixtures("fixed_date")
@pytest.mark.parametrize("text", TEXTS_WITHOUT_LEARNABLE_WORDS)
def test_a_file_without_learnable_words_may_come_first(tmp_path: Path, corpus_path: Path, text: str) -> None:
    """Files are often sorted by name, so a title page can come before the text."""
    title_path = tmp_path / "title-page.txt"
    title_path.write_text(text, encoding="utf-8")

    casewise.train([corpus_path, title_path], tmp_path / "last", limits=LIMITS)
    casewise.train([title_path, corpus_path], tmp_path / "first", limits=LIMITS)

    assert _read_files(tmp_path / "first") == _read_files(tmp_path / "last")


@pytest.mark.usefixtures("fixed_date")
def test_metadata_tells_where_a_model_comes_from(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.txt"
    lines = [
        # "The" could owe its capital to its position. Numbers and marks are not words.
        "The 25 cars, red cars",
        "",
        "BREAKING NEWS",
        "we met Bob",
    ]
    corpus_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config = casewise.TrainingConfig(min_word_count=2)

    casewise.train([corpus_path], tmp_path / "model", config, limits=LIMITS)

    metadata = json.loads((tmp_path / "model/metadata.json").read_text())
    assert metadata["format_version"] == 4
    assert metadata["casewise_version"] == importlib.metadata.version("casewise")
    assert metadata["training_date"] == "2026-01-31"
    assert metadata["statistics"] == {
        "lines": 3,
        "words": 9,
        "learned_words": 6,
        "vocabulary_size": 1,  # cars
        "rare_words": 4,  # red, we, met, Bob
    }


def test_existing_model_is_kept_unless_overwriting(tmp_path: Path, corpus_path: Path) -> None:
    model_path = tmp_path / "model"
    casewise.train([corpus_path], model_path, limits=LIMITS)
    before = _read_files(model_path)
    unigram = casewise.TrainingConfig(order=1)

    with pytest.raises(FileExistsError, match="already exists"):
        casewise.train([corpus_path], model_path, unigram, limits=LIMITS)
    assert _read_files(model_path) == before

    casewise.train([corpus_path], model_path, unigram, limits=LIMITS, overwrite=True)
    assert _read_files(model_path) != before


def test_overwrite_never_replaces_other_directories(tmp_path: Path, corpus_path: Path) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()

    with pytest.raises(FileExistsError, match="is not a model"):
        casewise.train([corpus_path], documents, limits=LIMITS, overwrite=True)


def test_overwrite_checks_the_content_of_the_metadata(tmp_path: Path, corpus_path: Path) -> None:
    """Many programs name a file metadata.json, so the name does not prove a model."""
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "metadata.json").write_text('{"album": "Iceland 2019"}')
    (photos / "001.jpg").write_bytes(b"the only copy")
    before = _read_files(photos)

    with pytest.raises(FileExistsError, match="is not a model"):
        casewise.train([corpus_path], photos, limits=LIMITS, overwrite=True)

    assert _read_files(photos) == before


def test_failed_training_leaves_nothing_behind(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.write_bytes(b"caf\xe9\n")
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    limits = casewise.ResourceLimits(workers=1, work_dir=work_dir)

    with pytest.raises(casewise.CorpusError, match="not valid UTF-8"):
        casewise.train([corpus_path], tmp_path / "model", limits=limits)

    assert not (tmp_path / "model").exists()
    assert not list(work_dir.iterdir())


def test_empty_corpus_is_an_error(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.txt"
    corpus_path.touch()

    with pytest.raises(casewise.CorpusError, match="no words"):
        casewise.train([corpus_path], tmp_path / "model", limits=LIMITS)


def test_custom_tokenizer_is_required_again_to_load(tmp_path: Path, corpus_path: Path) -> None:
    model_path = tmp_path / "model"
    tokenizer = WhitespaceTokenizer()
    casewise.train([corpus_path], model_path, tokenizer=tokenizer, limits=LIMITS)

    with pytest.raises(casewise.ModelFormatError, match="'whitespace'"):
        casewise.Truecaser.load(model_path)
    model = casewise.Truecaser.load(model_path, tokenizer)
    assert model.truecase("in new york") == "in New York"


def test_loading_rejects_a_missing_model(tmp_path: Path) -> None:
    with pytest.raises(casewise.ModelFormatError, match="Cannot load a model"):
        casewise.Truecaser.load(tmp_path / "missing")


def test_loading_rejects_another_format_version(tmp_path: Path, corpus_path: Path) -> None:
    model_path = tmp_path / "model"
    casewise.train([corpus_path], model_path, limits=LIMITS)
    metadata_path = model_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata_path.write_text(json.dumps(metadata | {"format_version": 99}))

    with pytest.raises(casewise.ModelFormatError, match="version 99"):
        casewise.Truecaser.load(model_path)


def test_models_from_before_the_smoothing_setting_still_load(tmp_path: Path, corpus_path: Path) -> None:
    model_path = tmp_path / "model"
    casewise.train([corpus_path], model_path, limits=LIMITS)
    metadata_path = model_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    del metadata["config"]["smoothing"]
    metadata_path.write_text(json.dumps(metadata | {"format_version": 1}))

    assert casewise.Truecaser.load(model_path).truecase("in new york") == "in New York"


def test_models_from_before_rare_words_still_load(tmp_path: Path) -> None:
    # Older models keep working, but go on guessing the casing of rare words.
    corpus_path = tmp_path / "corpus.txt"
    sentences = [*conftest.CONTEXT_CORPUS * conftest.REPETITIONS, "we visited Barcelona together"]
    corpus_path.write_text("\n".join(sentences), encoding="utf-8")
    model_path = tmp_path / "model"
    casewise.train([corpus_path], model_path, limits=LIMITS)
    (model_path / "rare_words.txt").unlink()
    with pytest.raises(casewise.ModelFormatError, match=r"rare_words\.txt"):
        casewise.Truecaser.load(model_path)

    metadata_path = model_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata_path.write_text(json.dumps(metadata | {"format_version": 2}))

    model = casewise.Truecaser.load(model_path)
    assert model.truecase("in new york") == "in New York"
    assert not model.is_known("Barcelona")


def test_models_from_before_the_training_details_still_load(tmp_path: Path, corpus_path: Path) -> None:
    model_path = tmp_path / "model"
    casewise.train([corpus_path], model_path, limits=LIMITS)
    metadata_path = model_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    for name in ("casewise_version", "training_date", "statistics"):
        del metadata[name]
    metadata_path.write_text(json.dumps(metadata | {"format_version": 3}))

    assert casewise.Truecaser.load(model_path).truecase("in new york") == "in New York"


KNESER_NEY_CONFIGS = [casewise.TrainingConfig(smoothing="kneser-ney", order=order) for order in (1, 2, 3)]


@pytest.mark.parametrize("config", KNESER_NEY_CONFIGS, ids=lambda config: config.order)
def test_kneser_ney_uses_the_context_if_the_order_allows_it(
    tmp_path: Path, corpus_path: Path, config: casewise.TrainingConfig
) -> None:
    casewise.train([corpus_path], tmp_path / "model", config, limits=LIMITS)

    model = casewise.Truecaser.load(tmp_path / "model")

    city = "New York" if config.order > 1 else "new York"
    assert model.truecase("they live in NEW YORK") == f"they live in {city}"
    assert model.truecase("WE NEED NEW INFORMATION") == "we need new information"


INVALID_SETTINGS: list[tuple[dict[str, object], str]] = [
    ({"order": 4}, "order"),
    ({"smoothing": "kneser"}, "smoothing"),
    ({"min_word_count": 0}, "min_word_count"),
    ({"max_vocabulary_size": 2**21}, "max_vocabulary_size"),
    ({"min_candidate_share": 1.0}, "min_candidate_share"),
]


@pytest.mark.parametrize(("settings", "message"), INVALID_SETTINGS)
def test_invalid_settings_are_rejected(settings: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        casewise.TrainingConfig.model_validate(settings)


def test_training_without_duckdb_explains_what_to_install(
    tmp_path: Path, corpus_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "duckdb", None)  # Makes the import fail.

    with pytest.raises(casewise.MissingDependencyError, match=r"casewise\[train\]"):
        casewise.train([corpus_path], tmp_path / "model", limits=LIMITS)

    assert not (tmp_path / "model").exists()


def _truecase_and_check_duckdb(model_path: Path) -> tuple[str, bool]:
    text = casewise.Truecaser.load(model_path).truecase("in new york")
    return text, "duckdb" in sys.modules


def test_using_a_model_does_not_load_duckdb(tmp_path: Path, corpus_path: Path) -> None:
    # Recipients of a model install casewise without the extra for training.
    model_path = tmp_path / "model"
    casewise.train([corpus_path], model_path, limits=LIMITS)
    fresh_interpreter = multiprocessing.get_context("spawn")

    with concurrent.futures.ProcessPoolExecutor(1, fresh_interpreter) as executor:
        result = executor.submit(_truecase_and_check_duckdb, model_path).result()

    assert result == ("in New York", False)
