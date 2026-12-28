"""Pydantic models for settings and saved models."""

import datetime
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Self, TypeAlias

import pydantic

from casewise import casing, constants

SmoothingMethod: TypeAlias = Literal["interpolation", "kneser-ney"]


class PreparationConfig(pydantic.BaseModel, frozen=True, extra="forbid"):
    """How to divide a raw text. The rest of the sentences are for training.

    Attributes:
        validation_share: Share of the sentences for comparing models, or 0 for none.
        test_share: Share of the sentences for the final evaluation, or 0 for none.
    """

    validation_share: float = pydantic.Field(default=0.05, ge=0, lt=1)
    test_share: float = pydantic.Field(default=0.05, ge=0, lt=1)

    @pydantic.model_validator(mode="after")
    def _check_training_share(self) -> Self:
        if self.validation_share + self.test_share >= 1:
            raise ValueError("the shares leave no sentences for training")
        return self


class TrainingConfig(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Settings that affect the trained model. They are saved with it.

    Attributes:
        order: Longest n-gram used: 1 for the unigram baseline, up to 3.
        smoothing: How n-grams of different lengths are combined. ``"interpolation"``
            gives each length a fixed weight. ``"kneser-ney"`` decides separately for
            each context. Without effect if the order is 1.
        min_word_count: Only the casing of rarer surface forms is remembered. Together
            they teach the model in which contexts unknown words have capitals.
        min_ngram_count: Rarer bigrams and trigrams are dropped to save space.
        max_vocabulary_size: Most surface forms kept, most frequent first. This
            includes the rare ones.
        max_candidates: Most casings considered for one word.
        min_candidate_share: Casings rarer than this share of a word's uses are
            treated as noise and never produced.
        min_pattern_words: Capitalised words that must share their first letters
            before an unusual pattern such as ``IJ`` is learned.
        min_pattern_share: Share of those words that must follow the pattern.
        max_pattern_prefix: Most first letters a pattern may depend on.
        uniform_weight: Probability spread evenly over the vocabulary, so that an
            unseen casing is unlikely but not impossible.
    """

    order: int = pydantic.Field(default=3, ge=1, le=constants.MAX_ORDER)
    smoothing: SmoothingMethod = "interpolation"
    min_word_count: int = pydantic.Field(default=4, ge=1)
    min_ngram_count: int = pydantic.Field(default=1, ge=1)
    max_vocabulary_size: int = pydantic.Field(
        default=constants.MAX_VOCABULARY_SIZE, ge=1, le=constants.MAX_VOCABULARY_SIZE
    )
    max_candidates: int = pydantic.Field(default=4, ge=1)
    min_candidate_share: float = pydantic.Field(default=0.001, ge=0, lt=1)
    min_pattern_words: int = pydantic.Field(default=10, ge=1)
    min_pattern_share: float = pydantic.Field(default=0.6, gt=0.5, le=1)
    max_pattern_prefix: int = pydantic.Field(default=3, ge=1)
    uniform_weight: float = pydantic.Field(default=0.001, gt=0, lt=1)

    @property
    def uses_kneser_ney(self) -> bool:
        """Whether the model needs the additional tables of Kneser-Ney smoothing."""
        return self.smoothing == "kneser-ney" and self.order > 1


class SearchSpace(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Values to try for each training setting when looking for the best ones.

    Every combination is tried, so each additional value multiplies the running time.
    A setting without values keeps the one it has in the training settings.

    The attributes are those of `TrainingConfig`. By default, only settings that made a
    difference in tests on several corpora have values.

    Attributes:
        order: Values for `TrainingConfig.order`.
        smoothing: Values for `TrainingConfig.smoothing`.
        min_word_count: Values for `TrainingConfig.min_word_count`.
        min_ngram_count: Values for `TrainingConfig.min_ngram_count`.
        max_vocabulary_size: Values for `TrainingConfig.max_vocabulary_size`.
        max_candidates: Values for `TrainingConfig.max_candidates`.
        min_candidate_share: Values for `TrainingConfig.min_candidate_share`.
        min_pattern_words: Values for `TrainingConfig.min_pattern_words`.
        min_pattern_share: Values for `TrainingConfig.min_pattern_share`.
        max_pattern_prefix: Values for `TrainingConfig.max_pattern_prefix`.
        uniform_weight: Values for `TrainingConfig.uniform_weight`.
    """

    order: tuple[int, ...] = (1, 2, 3)
    smoothing: tuple[SmoothingMethod, ...] = ("interpolation", "kneser-ney")
    min_word_count: tuple[int, ...] = (1, 2, 4, 7)
    min_ngram_count: tuple[int, ...] = (1, 2, 3)
    max_vocabulary_size: tuple[int, ...] = ()
    max_candidates: tuple[int, ...] = ()
    min_candidate_share: tuple[float, ...] = (0.0, 0.001, 0.01)
    min_pattern_words: tuple[int, ...] = ()
    min_pattern_share: tuple[float, ...] = ()
    max_pattern_prefix: tuple[int, ...] = ()
    uniform_weight: tuple[float, ...] = ()

    @pydantic.model_validator(mode="after")
    def _check_values(self) -> Self:
        for name, values in self:
            for value in values:
                TrainingConfig.model_validate({name: value})
        return self


class ResourceLimits(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Machine resources for preparing and training. They never change the result.

    Attributes:
        workers: Counting processes, or None for one per available CPU.
        memory_limit: Memory DuckDB may use before spilling to disk, such as
            ``"12GB"``. Worker processes and Python need memory on top of this.
        work_dir: Directory for temporary files, or None for the system default.
        block_size: Bytes of text handed to a worker at a time.
        queued_blocks_per_worker: Blocks read ahead for each worker.
    """

    workers: int | None = pydantic.Field(default=None, ge=1)
    memory_limit: str = pydantic.Field(default="12GB", min_length=1)
    work_dir: Path | None = None
    block_size: int = pydantic.Field(default=constants.DEFAULT_BLOCK_SIZE, ge=1)
    queued_blocks_per_worker: int = pydantic.Field(default=2, ge=1)


class InferenceConfig(pydantic.BaseModel, frozen=True, extra="forbid"):
    """Settings of the command line for using a model.

    Attributes:
        capitalize_first: Start every line with a capital.
        lines_per_batch: Lines decoded together. Larger batches are faster, but
            delay the output.
    """

    capitalize_first: bool = False
    lines_per_batch: int = pydantic.Field(default=constants.DEFAULT_LINES_PER_BATCH, ge=1)


class TrainingStatistics(pydantic.BaseModel, frozen=True, extra="forbid"):
    """How much text a model was trained on, and how much it kept.

    Attributes:
        lines: Lines of the corpus that are not blank.
        words: Words of the corpus, without numbers and punctuation.
        learned_words: Those of `words` whose casing was informative. The others are
            capitals explained by their position and lines entirely in upper case.
        vocabulary_size: Surface forms whose context the model knows.
        rare_words: Surface forms of which the model only remembers the casing.
    """

    lines: int = pydantic.Field(ge=0)
    words: int = pydantic.Field(ge=0)
    learned_words: int = pydantic.Field(ge=0)
    vocabulary_size: int = pydantic.Field(ge=0)
    rare_words: int = pydantic.Field(ge=0)


class ModelMetadata(pydantic.BaseModel, frozen=True, extra="forbid"):
    """What a saved model needs besides its vocabulary and n-grams.

    The version, date and statistics only inform the reader. They are None for models
    from before format version 4.

    Attributes:
        casewise_version: Version of casewise that trained the model.
        training_date: Day in UTC on which the model was built.
        tokenizer_name: Tokenizer used in training, required again for truecasing.
        statistics: Size of the corpus and of what the model kept from it.
        config: Settings the model was trained with.
        weights: Interpolation weights for each number of known context words,
            starting with none. Each row goes from the unigram to the longest n-gram
            that fits. Empty with Kneser-Ney smoothing.
        capital_patterns: Unusual capitalisation by lower-case prefix.
    """

    casewise_version: str | None = None
    training_date: datetime.date | None = None
    tokenizer_name: str
    statistics: TrainingStatistics | None = None
    config: TrainingConfig
    weights: tuple[tuple[float, ...], ...]
    capital_patterns: Mapping[str, casing.CapitalPattern]
