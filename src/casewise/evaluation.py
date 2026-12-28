"""Measuring how well a model restores correctly cased text."""

import collections
import dataclasses
from collections.abc import Iterable, Iterator, Mapping
from typing import NamedTuple, Protocol

from casewise import casing, constants, corpus, tokenization, truecaser


@dataclasses.dataclass(frozen=True, kw_only=True)
class ClassScore:
    """Result for one casing class. A word counts as correct if it matches exactly.

    Attributes:
        precision: Share of the words given this class that are correct.
        recall: Share of the words of this class that are correct.
        f1: Harmonic mean of precision and recall.
        support: Number of words of this class in the reference.
    """

    precision: float
    recall: float
    f1: float
    support: int


@dataclasses.dataclass(frozen=True, kw_only=True)
class EvaluationReport:
    """Agreement with a reference, over words that have casing.

    Attributes:
        words: Number of words compared.
        accuracy: Share of words restored exactly.
        lowercase_accuracy: Accuracy of leaving everything in lower case.
        unknown_words: Number of compared words that the model never saw in training.
        unknown_accuracy: Accuracy on those words, or None if there are none.
        class_scores: Scores by casing class of the reference.
    """

    words: int
    accuracy: float
    lowercase_accuracy: float
    unknown_words: int
    unknown_accuracy: float | None
    class_scores: Mapping[casing.CasingClass, ClassScore]


class LineTruecaser(Protocol):
    """Anything that restores text line by line, such as `casewise.Truecaser`."""

    def truecase_lines(self, lines: Iterable[str], *, lines_per_batch: int = ...) -> Iterator[str]:
        """Restore the casing of many sentences, in order.

        Args:
            lines: Sentences to restore.
            lines_per_batch: Number of lines decoded together.

        Returns:
            Iterator of restored sentences in input order.
        """
        ...


class Comparison(NamedTuple):
    """A word of the reference and what the model made of it.

    Attributes:
        expected: Correctly cased reference word.
        predicted: Word casing produced by the model.
    """

    expected: str
    predicted: str


def evaluate(
    model: truecaser.Truecaser,
    reference_lines: Iterable[str],
    tokenizer: tokenization.Tokenizer | None = None,
    *,
    lines_per_batch: int = constants.DEFAULT_LINES_PER_BATCH,
) -> EvaluationReport:
    """Lower-case a reference text, restore it and compare the result.

    Positional capitals and lines entirely in upper case are left out, because they
    do not show the true case of a word.
    If no comparable words remain, `ValueError` is raised.

    Args:
        model: The model to evaluate.
        reference_lines: Correctly cased text that was not used for training.
        tokenizer: The tokenizer of the model, if it is not the default.
        lines_per_batch: Lines decoded together.

    Returns:
        Accuracy and per-class scores for the evaluated words.
    """
    comparisons = compare(model, reference_lines, tokenizer or tokenization.UnicodeTokenizer(), lines_per_batch)
    return summarize(comparisons, model)


def summarize(comparisons: Iterable[Comparison], model: truecaser.Truecaser) -> EvaluationReport:
    """Calculate all scores from the comparison of single words.

    Args:
        comparisons: Reference and predicted words.
        model: Model used to identify words absent from training.

    Returns:
        Overall and per-class evaluation scores.

    Raises:
        ValueError: If there are no words to compare.
    """
    totals: collections.Counter[casing.CasingClass] = collections.Counter()
    predictions: collections.Counter[casing.CasingClass] = collections.Counter()
    hits: collections.Counter[casing.CasingClass] = collections.Counter()
    unknown_words = unknown_hits = 0
    for expected, predicted in comparisons:
        is_hit = expected == predicted
        totals[casing.classify(expected)] += 1
        predictions[casing.classify(predicted)] += 1
        hits[casing.classify(expected)] += is_hit
        if not model.is_known(expected):
            unknown_words += 1
            unknown_hits += is_hit
    if not totals:
        raise ValueError("The reference has no words to compare")
    return EvaluationReport(
        words=totals.total(),
        accuracy=hits.total() / totals.total(),
        lowercase_accuracy=totals[casing.CasingClass.LOWER] / totals.total(),
        unknown_words=unknown_words,
        unknown_accuracy=unknown_hits / unknown_words if unknown_words else None,
        class_scores={
            casing_class: _score_class(hits[casing_class], predictions[casing_class], totals[casing_class])
            for casing_class in casing.CasingClass
            if casing_class is not casing.CasingClass.CASELESS
        },
    )


def compare(
    model: LineTruecaser,
    reference_lines: Iterable[str],
    tokenizer: tokenization.Tokenizer,
    lines_per_batch: int = constants.DEFAULT_LINES_PER_BATCH,
) -> Iterator[Comparison]:
    """Restore a lower-cased reference and yield each word that has a true case.

    Args:
        model: Object that restores sentences line by line.
        reference_lines: Correctly cased sentences to compare.
        tokenizer: Tokenizer used by the model.
        lines_per_batch: Number of lines decoded together.

    Yields:
        Each comparable reference word and its prediction.
    """
    references = [line for line in map(casing.normalize, reference_lines) if not corpus.is_upper_line(line)]
    predictions = model.truecase_lines(
        (_to_lower(line, tokenizer) for line in references), lines_per_batch=lines_per_batch
    )
    for reference, prediction in zip(references, predictions, strict=True):
        tokens = corpus.split_tokens(reference, tokenizer)
        starts = corpus.flag_sentence_starts(tokens)
        predicted_tokens = corpus.split_tokens(prediction, tokenizer)
        for token, is_start, predicted in zip(tokens, starts, predicted_tokens, strict=True):
            is_caseless = casing.classify(token) is casing.CasingClass.CASELESS
            if not is_caseless and not corpus.is_positional_capital(token, is_start):
                yield Comparison(token, predicted)


def _to_lower(line: str, tokenizer: tokenization.Tokenizer) -> str:
    spans = list(tokenizer.find_spans(line))
    keys = [casing.lookup_key(line[start:end]) for start, end in spans]
    return tokenization.replace_tokens(line, spans, keys)


def _score_class(hits: int, predicted: int, expected: int) -> ClassScore:
    return ClassScore(
        precision=hits / predicted if predicted else 0.0,
        recall=hits / expected if expected else 0.0,
        f1=2 * hits / (predicted + expected) if predicted + expected else 0.0,
        support=expected,
    )
