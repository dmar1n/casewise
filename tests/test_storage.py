import dataclasses
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import casewise
from casewise import storage
from tests import conftest


@pytest.fixture(scope="module")
def trained_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a model with every kind of file. Tests must only change copies of it."""
    directory = tmp_path_factory.mktemp("storage")
    corpus_path = directory / "corpus.txt"
    corpus_path.write_text("\n".join(conftest.CONTEXT_CORPUS * conftest.REPETITIONS))
    casewise.train(
        [corpus_path],
        directory / "model",
        casewise.TrainingConfig(smoothing="kneser-ney"),
        limits=casewise.ResourceLimits(workers=1),
    )
    return directory / "model"


@pytest.fixture
def model_path(tmp_path: Path, trained_path: Path) -> Path:
    return shutil.copytree(trained_path, tmp_path / "model")


def _add_word(model_path: Path) -> None:
    with (model_path / "vocabulary.txt").open("a", encoding="utf-8") as file:
        file.write("zebra\n")


def _add_weights(model_path: Path) -> None:
    metadata_path = model_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata_path.write_text(json.dumps(metadata | {"weights": [[1.0]]}))


def _shorten_array(path: Path) -> None:
    np.save(path, np.load(path)[:-1])


def _shorten_continuations(model_path: Path) -> None:
    _shorten_array(model_path / "continuation_frequencies.npy")


def _shorten_ngrams(model_path: Path) -> None:
    _shorten_array(model_path / "ngram2_frequencies.npy")


def _shorten_backoff_weights(model_path: Path) -> None:
    _shorten_array(model_path / "ngram3_backoff_weights.npy")


def _change_key_type(model_path: Path) -> None:
    keys_path = model_path / "ngram2_keys.npy"
    np.save(keys_path, np.load(keys_path).astype(np.int64))


DAMAGES: list[tuple[Callable[[Path], None], str]] = [
    (_add_word, "the vocabulary and word frequencies differ in size"),
    (_add_weights, "the weights do not match the order"),
    (_shorten_continuations, "the word frequency files differ in size"),
    (_shorten_ngrams, "the n-gram files do not match"),
    (_shorten_backoff_weights, "the n-gram files do not match"),
    (_change_key_type, "the n-gram files do not match"),
]


@pytest.mark.parametrize(("damage", "message"), DAMAGES)
def test_files_that_do_not_belong_together_are_rejected(
    model_path: Path, damage: Callable[[Path], None], message: str
) -> None:
    # Without this check, a mixed-up model would restore wrong casing silently.
    damage(model_path)

    with pytest.raises(casewise.ModelFormatError, match=message):
        casewise.Truecaser.load(model_path)


def test_a_failed_replacement_restores_the_old_model(
    tmp_path: Path,
    trained_path: Path,
    model_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_model = storage.load(trained_path)
    new_model = dataclasses.replace(old_model, rare_words=["Barcelona"])
    rename = Path.rename

    def rename_unless_new(source: Path, target: Path) -> Path:
        if source.name == "new":
            raise PermissionError("the directory is in use")
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", rename_unless_new)

    with pytest.raises(PermissionError, match="the directory is in use"):
        storage.save(new_model, model_path, overwrite=True)

    assert storage.load(model_path).rare_words == old_model.rare_words
    assert list(tmp_path.iterdir()) == [model_path]
