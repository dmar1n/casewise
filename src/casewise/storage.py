"""Saving and loading models as a directory of plain data files."""

import contextlib
import dataclasses
import json
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Final

import numpy as np

from casewise import constants, exceptions, language_model, models

_METADATA_FILE: Final = "metadata.json"
_VOCABULARY_FILE: Final = "vocabulary.txt"
_RARE_WORDS_FILE: Final = "rare_words.txt"
_WORD_FREQUENCIES_FILE: Final = "word_frequencies.npy"
_CONTINUATION_FREQUENCIES_FILE: Final = "continuation_frequencies.npy"


@dataclasses.dataclass(frozen=True, eq=False)
class KneserNeyTables:
    """What Kneser-Ney smoothing needs in addition to the n-grams.

    Attributes:
        continuation_frequencies: Probability by word ID, from the number of different
            words found before it.
        backoff_tables: Weights by context for bigrams and trigrams, as far as the
            order goes.
    """

    continuation_frequencies: language_model.Frequencies
    backoff_tables: tuple[language_model.NgramTable, ...]


@dataclasses.dataclass(frozen=True, eq=False)
class SavedModel:
    """Everything stored in a model directory.

    Attributes:
        metadata: Settings, weights and capital patterns.
        words: Vocabulary in word ID order, starting at `constants.FIRST_WORD_ID`.
        rare_words: Surface forms outside the vocabulary, with the casings of a word
            next to each other and the most frequent one first.
        word_frequencies: Relative frequency by word ID.
        ngram_tables: Tables for bigrams and trigrams, as far as the order goes.
        kneser_ney: Additional tables, or None with another smoothing method.
    """

    metadata: models.ModelMetadata
    words: list[str]
    rare_words: list[str]
    word_frequencies: language_model.Frequencies
    ngram_tables: tuple[language_model.NgramTable, ...]
    kneser_ney: KneserNeyTables | None = None


@contextlib.contextmanager
def create_directory(path: Path) -> Iterator[Path]:
    """Yield a temporary directory that becomes ``path`` if nothing goes wrong.

    Args:
        path: Destination directory.

    Yields:
        Temporary directory to populate.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as directory:
        new_path = Path(directory) / "new"
        new_path.mkdir()
        yield new_path
        new_path.rename(path)


def check_target(path: Path, *, overwrite: bool) -> None:
    """Make sure a model may be written to a path.

    Raises:
        FileExistsError: If the path exists and may not be replaced. Anything that is
            not a model is never replaced, even with ``overwrite``.

    Args:
        path: Destination path to check.
        overwrite: Whether an existing model may be replaced.
    """
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(f"{path} already exists")
    if not _is_model(path):
        raise FileExistsError(f"{path} is not a model, so it will not be replaced")


def _is_model(path: Path) -> bool:
    """Tell a model from other directories that contain a file of the same name."""
    try:
        _read_metadata(path / _METADATA_FILE)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def save(model: SavedModel, path: Path, *, overwrite: bool = False) -> None:
    """Write a model so that the target is either complete or untouched.

    Raises:
        OSError: If the model cannot be written or the target cannot be replaced.

    Args:
        model: Model data to save.
        path: Destination directory.
        overwrite: Whether an existing model may be replaced.
    """
    check_target(path, overwrite=overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as directory:
        new_path = Path(directory) / "new"
        new_path.mkdir()
        _write_files(model, new_path)
        # Something else can have appeared at the path while the files were written.
        check_target(path, overwrite=overwrite)
        if not path.exists():
            new_path.rename(path)
            return
        old_path = Path(directory) / "old"
        path.rename(old_path)
        try:
            new_path.rename(path)
        except OSError:
            old_path.rename(path)
            raise


def load(path: Path) -> SavedModel:
    """Read a model. Large arrays stay on disk and are read when needed.

    A missing, damaged or incompatible model raises `exceptions.ModelFormatError`.

    Args:
        path: Model directory.

    Returns:
        Loaded model data.
    """
    with _format_errors(path):
        version, metadata = _read_metadata(path / _METADATA_FILE)
        model = SavedModel(
            metadata=metadata,
            words=_read_words(path / _VOCABULARY_FILE),
            rare_words=_read_words(path / _RARE_WORDS_FILE) if version >= constants.RARE_WORDS_FORMAT_VERSION else [],
            word_frequencies=np.load(path / _WORD_FREQUENCIES_FILE, allow_pickle=False),
            ngram_tables=tuple(
                _load_table(_keys_file(path, length), _frequencies_file(path, length))
                for length in range(2, metadata.config.order + 1)
            ),
            kneser_ney=_load_kneser_ney(path, metadata.config.order) if metadata.config.uses_kneser_ney else None,
        )
        _check_consistency(model)
    return model


def _load_kneser_ney(path: Path, order: int) -> KneserNeyTables:
    return KneserNeyTables(
        continuation_frequencies=np.load(path / _CONTINUATION_FREQUENCIES_FILE, allow_pickle=False),
        backoff_tables=tuple(
            _load_table(_backoff_keys_file(path, length), _backoff_weights_file(path, length))
            for length in range(2, order + 1)
        ),
    )


def _load_table(keys_path: Path, frequencies_path: Path) -> language_model.NgramTable:
    return language_model.NgramTable(
        np.load(keys_path, "r", allow_pickle=False), np.load(frequencies_path, "r", allow_pickle=False)
    )


def _write_files(model: SavedModel, path: Path) -> None:
    metadata = {"format_version": constants.MODEL_FORMAT_VERSION, **model.metadata.model_dump(mode="json")}
    (path / _METADATA_FILE).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_words(model.words, path / _VOCABULARY_FILE)
    _write_words(model.rare_words, path / _RARE_WORDS_FILE)
    np.save(path / _WORD_FREQUENCIES_FILE, model.word_frequencies)
    for length, table in enumerate(model.ngram_tables, start=2):
        np.save(_keys_file(path, length), table.keys)
        np.save(_frequencies_file(path, length), table.frequencies)
    if model.kneser_ney is not None:
        np.save(path / _CONTINUATION_FREQUENCIES_FILE, model.kneser_ney.continuation_frequencies)
        for length, table in enumerate(model.kneser_ney.backoff_tables, start=2):
            np.save(_backoff_keys_file(path, length), table.keys)
            np.save(_backoff_weights_file(path, length), table.frequencies)


def _write_words(words: Iterable[str], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        file.writelines(f"{word}\n" for word in words)


def _read_words(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as file:
        return file.read().split("\n")[:-1]


def _read_metadata(path: Path) -> tuple[int, models.ModelMetadata]:
    """Return the format version and the metadata."""
    content = json.loads(path.read_text(encoding="utf-8"))
    version = content.pop("format_version")
    if version not in constants.READABLE_FORMAT_VERSIONS:
        raise ValueError(f"format version {version} is not supported")
    return version, models.ModelMetadata.model_validate(content)


def _check_consistency(model: SavedModel) -> None:
    if len(model.word_frequencies) != len(model.words) + constants.FIRST_WORD_ID:
        raise ValueError("the vocabulary and word frequencies differ in size")
    config = model.metadata.config
    row_lengths = [len(row) for row in model.metadata.weights]
    if row_lengths != ([] if config.uses_kneser_ney else [*range(1, config.order + 1)]):
        raise ValueError("the weights do not match the order")
    tables = model.ngram_tables
    if model.kneser_ney is not None:
        tables += model.kneser_ney.backoff_tables
        if model.kneser_ney.continuation_frequencies.shape != (model.word_frequencies.shape):
            raise ValueError("the word frequency files differ in size")
    for table in tables:
        if table.keys.dtype != np.uint64 or table.keys.shape != table.frequencies.shape:
            raise ValueError("the n-gram files do not match")


@contextlib.contextmanager
def _format_errors(path: Path) -> Iterator[None]:
    try:
        yield
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise exceptions.ModelFormatError(f"Cannot load a model from {path}: {error}") from error


def _keys_file(path: Path, length: int) -> Path:
    return path / f"ngram{length}_keys.npy"


def _frequencies_file(path: Path, length: int) -> Path:
    return path / f"ngram{length}_frequencies.npy"


def _backoff_keys_file(path: Path, length: int) -> Path:
    return path / f"ngram{length}_backoff_keys.npy"


def _backoff_weights_file(path: Path, length: int) -> Path:
    return path / f"ngram{length}_backoff_weights.npy"
