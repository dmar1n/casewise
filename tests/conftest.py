"""Shared fixtures."""

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Final, TypeAlias

import pytest

import casewise

CONTEXT_CORPUS = (
    "we moved to New York last year",
    "they live in New York now",
    "this is new information for us",
    "we need new information now",
    "the new information was good",
    "she likes New York a lot",
    "my new car is here",
    "he works for NASA and the EU",
    "my iPhone is new",
    "they met Angela Merkel in Berlin",
)

REPETITIONS: Final = casewise.TrainingConfig().min_word_count
"""How often to repeat sentences so that the model learns the context of every word."""

TrainModel: TypeAlias = Callable[..., casewise.Truecaser]


@pytest.fixture(scope="session")
def train_model(tmp_path_factory: pytest.TempPathFactory) -> TrainModel:
    """Return a function that trains a model on a few sentences."""

    def train(
        sentences: Iterable[str], config: casewise.TrainingConfig | None = None
    ) -> casewise.Truecaser:
        directory: Path = tmp_path_factory.mktemp("training")
        corpus_path = directory / "corpus.txt"
        corpus_path.write_text("\n".join(sentences) + "\n", encoding="utf-8")
        casewise.train(
            [corpus_path],
            directory / "model",
            config,
            limits=casewise.ResourceLimits(workers=1, work_dir=directory),
        )
        return casewise.Truecaser.load(directory / "model")

    return train


@pytest.fixture(scope="session")
def trigram_model(train_model: TrainModel) -> casewise.Truecaser:
    return train_model(CONTEXT_CORPUS * REPETITIONS)
