"""Restoring the casing of text with a trained model."""

import itertools
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple, Self

from casewise import (
    casing,
    compatibility,
    constants,
    corpus,
    decoding,
    exceptions,
    language_model,
    storage,
    tokenization,
    vocabulary,
)


class _Candidates(NamedTuple):
    word_ids: tuple[int, ...]
    forms: tuple[str, ...]


class _Sentence(NamedTuple):
    text: str
    spans: list[tuple[int, int]]
    tokens: list[str]
    first_word: int | None
    candidates: list[_Candidates]


class Truecaser:
    """Restores the casing of text, one sentence per line.

    Only casing changes: letters, punctuation and spacing are kept. Words that change
    are returned in Unicode NFC form.

    Examples:
        >>> truecaser = Truecaser.load(Path("english.model"))  # doctest: +SKIP
        >>> truecaser.truecase("she moved to new york")  # doctest: +SKIP
        'she moved to New York'
    """

    def __init__(self, model: storage.SavedModel, tokenizer: tokenization.Tokenizer) -> None:
        """Prepare a model for use. `Truecaser.load` is usually more convenient.

        Raises:
            exceptions.ModelFormatError: If the model was trained with another tokenizer.

        Args:
            model: Trained model data.
            tokenizer: Tokenizer used to split input text.
        """
        if tokenizer.name != model.metadata.tokenizer_name:
            raise exceptions.ModelFormatError(
                f"The model needs the tokenizer {model.metadata.tokenizer_name!r}, not {tokenizer.name!r}"
            )
        self._tokenizer = tokenizer
        self._words = model.words
        self._patterns = model.metadata.capital_patterns
        self._word_ids_by_key = vocabulary.find_candidates(model.words, model.word_frequencies, model.metadata.config)
        self._rare_forms_by_key = {
            key: tuple(forms) for key, forms in itertools.groupby(model.rare_words, casing.lookup_key)
        }
        self._language_model = _create_language_model(model)

    @classmethod
    def load(cls, path: Path, tokenizer: tokenization.Tokenizer | None = None) -> Self:
        """Load a model from disk.

        A missing, damaged or incompatible model raises `exceptions.ModelFormatError`.

        Args:
            path: Model directory written by `casewise.train`.
            tokenizer: The tokenizer used in training, if it was not the default.

        Returns:
            A ready-to-use truecaser.
        """
        return cls(storage.load(path), tokenizer or tokenization.UnicodeTokenizer())

    def is_known(self, word: str) -> bool:
        """Tell whether the model saw a word in training, in any casing.

        Args:
            word: Word to check.

        Returns:
            Whether the word or another casing of it appeared in training.
        """
        key = casing.lookup_key(word)
        return key in self._word_ids_by_key or key in self._rare_forms_by_key

    def truecase(self, text: str, *, capitalize_first: bool = False) -> str:
        """Restore the casing of one sentence.

        Args:
            text: The sentence, in any casing.
            capitalize_first: Start the sentence with a capital, for readers. By
                default the first word gets the casing it would have elsewhere.

        Returns:
            The sentence with its casing restored.
        """
        return next(self.truecase_lines([text], capitalize_first=capitalize_first))

    def truecase_lines(
        self,
        lines: Iterable[str],
        *,
        capitalize_first: bool = False,
        lines_per_batch: int = constants.DEFAULT_LINES_PER_BATCH,
    ) -> Iterator[str]:
        """Restore the casing of many sentences, reading them as needed.

        Args:
            lines: One sentence per line. Line endings are kept.
            capitalize_first: Start each sentence with a capital.
            lines_per_batch: Lines decoded together. Larger batches are faster, but
                delay the output.

        Yields:
            Sentences with their casing restored, in input order.
        """
        for batch in compatibility.batched(lines, lines_per_batch):
            sentences = [self._analyze(line) for line in batch]
            lattices = [[candidates.word_ids for candidates in sentence.candidates] for sentence in sentences]
            choices = decoding.decode(lattices, self._language_model)
            for sentence, choice in zip(sentences, choices, strict=True):
                yield self._render(sentence, choice, capitalize_first)

    def _analyze(self, text: str) -> _Sentence:
        spans = list(self._tokenizer.find_spans(text))
        tokens = [text[start:end] for start, end in spans]
        starts = corpus.flag_sentence_starts(tokens)
        is_upper_line = corpus.is_upper_line(text)
        return _Sentence(
            text=text,
            spans=spans,
            tokens=tokens,
            first_word=starts.index(True) if True in starts else None,
            candidates=[
                self._find_candidates(
                    token, is_case_informative=not (is_upper_line or corpus.is_positional_capital(token, is_start))
                )
                for token, is_start in zip(tokens, starts, strict=True)
            ],
        )

    def _find_candidates(self, token: str, *, is_case_informative: bool) -> _Candidates:
        key = casing.lookup_key(token)
        word_ids = self._word_ids_by_key.get(key)
        if word_ids is not None:
            forms = tuple(self._words[word_id - constants.FIRST_WORD_ID] for word_id in word_ids)
            return _Candidates(word_ids, forms)

        word = casing.normalize(token)
        casing_class = casing.classify(word)
        is_unchangeable = casing_class is casing.CasingClass.CASELESS
        has_capital = casing_class is not casing.CasingClass.LOWER
        if is_unchangeable or (has_capital and is_case_informative):
            # This includes rare words: a capital in the text says more about them than
            # the few times they were seen in training.
            return _create_unknown_candidates((word,))
        rare_forms = self._rare_forms_by_key.get(key)
        if rare_forms is not None:
            return _create_unknown_candidates(rare_forms)
        return self._generate_candidates(key)

    def _generate_candidates(self, key: str) -> _Candidates:
        generated = (
            (key, constants.UNKNOWN_LOWER_ID),
            (casing.to_capitalized(key, self._patterns), constants.UNKNOWN_TITLE_ID),
            (casing.to_upper(key), constants.UNKNOWN_UPPER_ID),
        )
        word_id_by_form: dict[str, int] = {}
        for form, word_id in generated:
            if form is not None:
                word_id_by_form.setdefault(form, word_id)
        return _Candidates(tuple(word_id_by_form.values()), tuple(word_id_by_form))

    def _render(self, sentence: _Sentence, choice: list[int], capitalize_first: bool) -> str:
        words = [candidates.forms[index] for candidates, index in zip(sentence.candidates, choice, strict=True)]
        if capitalize_first and sentence.first_word is not None:
            words[sentence.first_word] = casing.capitalize_sentence_start(words[sentence.first_word], self._patterns)
        replacements = [
            token if casing.normalize(token) == word else word
            for token, word in zip(sentence.tokens, words, strict=True)
        ]
        return tokenization.replace_tokens(sentence.text, sentence.spans, replacements)


def _create_unknown_candidates(forms: tuple[str, ...]) -> _Candidates:
    """Let the context choose between forms that are not in the vocabulary."""
    word_ids = tuple(vocabulary.find_word_id(form, {}) for form in forms)
    return _Candidates(word_ids, forms)


def _create_language_model(model: storage.SavedModel) -> decoding.ProbabilityModel:
    uniform_weight = model.metadata.config.uniform_weight
    if model.kneser_ney is not None:
        return language_model.KneserNeyModel(
            uniform_weight=uniform_weight,
            word_frequencies=model.kneser_ney.continuation_frequencies,
            ngram_tables=model.ngram_tables,
            backoff_tables=model.kneser_ney.backoff_tables,
        )
    return language_model.LanguageModel(
        weights=model.metadata.weights,
        uniform_weight=uniform_weight,
        word_frequencies=model.word_frequencies,
        ngram_tables=model.ngram_tables,
    )
