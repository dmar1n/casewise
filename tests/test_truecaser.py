import unicodedata
from collections.abc import Iterable, Iterator

import pytest
from hypothesis import given
from hypothesis import strategies as st

import casewise
from casewise import casing, corpus, tokenization
from tests import conftest

TOKENIZER = tokenization.UnicodeTokenizer()
KNOWN_WORDS = ["we", "new", "york", "information", "nasa", "iphone", "merkel", ","]


def _keys(text: str) -> list[str]:
    return [casing.lookup_key(token) for token in corpus.split_tokens(text, TOKENIZER)]


def _spacing(text: str) -> list[str]:
    spans = list(TOKENIZER.find_spans(text))
    ends = [0, *(end for _, end in spans)]
    starts = [*(start for start, _ in spans), len(text)]
    return [text[end:start] for end, start in zip(ends, starts, strict=True)]


@given(st.text())
def test_only_casing_changes(trigram_model: casewise.Truecaser, text: str) -> None:
    result = trigram_model.truecase(text, capitalize_first=True)

    assert _keys(result) == _keys(text)
    assert _spacing(result) == _spacing(text)


@given(st.lists(st.sampled_from(KNOWN_WORDS), min_size=1), st.randoms())
def test_input_casing_of_known_words_is_ignored(
    trigram_model: casewise.Truecaser, words: list[str], random: object
) -> None:
    text = " ".join(words)
    variants = [text.upper(), text.title(), text.swapcase()]

    results = {trigram_model.truecase(variant) for variant in (text, *variants)}

    assert len(results) == 1


def test_context_decides_between_casings(
    trigram_model: casewise.Truecaser,
) -> None:
    assert trigram_model.truecase("WE LIVE IN NEW YORK") == "we live in New York"
    assert trigram_model.truecase("we need new information") == (
        "we need new information"
    )


def test_unigram_model_cannot_use_context(
    train_model: conftest.TrainModel,
) -> None:
    # This is the weakness that justifies the trigram model.
    model = train_model(
        conftest.CONTEXT_CORPUS * conftest.REPETITIONS,
        casewise.TrainingConfig(order=1),
    )

    assert model.truecase("we live in new york") == "we live in new York"


UNKNOWN_WORD_CASES = [
    # Informative casing in the middle of a line is kept.
    ("we met McKinsey now", "we met McKinsey now"),
    ("we met Zork now", "we met Zork now"),
    # A line in upper case says nothing about single words.
    ("WE NEED XYZZY NOW", "we need xyzzy now"),
    # Neither does a capital that is only due to the position.
    ("Xyzzy is new", "xyzzy is new"),
]


@pytest.mark.parametrize(("text", "expected"), UNKNOWN_WORD_CASES)
def test_casing_of_unknown_words(
    trigram_model: casewise.Truecaser, text: str, expected: str
) -> None:
    assert trigram_model.truecase(text) == expected


def test_context_capitalises_unknown_names(train_model: conftest.TrainModel) -> None:
    # Names seen once teach the model that unknown words after "Mrs" are names.
    names = ("Smith", "Jones", "Brown", "Miller", "Baker")
    sentences = [f"we saw Mrs {name} there" for name in names]
    rare = [f"we saw {word} there" for word in ("birds", "cats", "dogs", "cows")]
    model = train_model(sentences + rare)

    assert model.truecase("we saw mrs lenon there") == "we saw Mrs Lenon there"
    assert model.truecase("we saw lenon there") == "we saw lenon there"


RARE_WORDS_CORPUS = (
    *conftest.CONTEXT_CORPUS * conftest.REPETITIONS,
    "we visited Barcelona together",
    "we need equipment now",
    "we like McKinsey a lot",
)
RARE_WORD_CASES = [
    # A guess from the context would write the first one in lower case.
    ("we moved to barcelona last year", "we moved to Barcelona last year"),
    ("they live in equipment now", "they live in equipment now"),
    ("THEY LIKE MCKINSEY", "they like McKinsey"),
    # Capitals in the input say more than a word that was seen only once.
    ("we need Equipment now", "we need Equipment now"),
]


@pytest.mark.parametrize(("text", "expected"), RARE_WORD_CASES)
def test_casing_of_rare_words_is_remembered(
    train_model: conftest.TrainModel, text: str, expected: str
) -> None:
    model = train_model(RARE_WORDS_CORPUS)

    assert model.truecase(text) == expected


def test_context_decides_between_rare_casings(train_model: conftest.TrainModel) -> None:
    names = ("Smith", "Jones", "Brown", "Miller", "Baker")
    sentences = [f"we saw Mrs {name} there" for name in names]
    rare = [f"we saw {word} there" for word in ("birds", "cats", "dogs", "baker")]
    model = train_model(sentences + rare)

    assert model.truecase("we saw mrs baker there") == "we saw Mrs Baker there"
    assert model.truecase("we saw baker there") == "we saw baker there"


def test_rare_words_count_as_known(train_model: conftest.TrainModel) -> None:
    model = train_model(RARE_WORDS_CORPUS)

    assert model.is_known("BARCELONA")
    assert not model.is_known("Madrid")


RARE_WORD_LIMITS = [
    # Limits on the size of a model must also hold for the words it only remembers.
    (casewise.TrainingConfig(max_vocabulary_size=1), False),
    (casewise.TrainingConfig(max_vocabulary_size=1_000), True),
]


@pytest.mark.parametrize(("config", "is_known"), RARE_WORD_LIMITS)
def test_vocabulary_size_limits_rare_words(
    train_model: conftest.TrainModel, config: casewise.TrainingConfig, *, is_known: bool
) -> None:
    model = train_model(RARE_WORDS_CORPUS, config)

    assert model.is_known("Barcelona") is is_known


def test_max_candidates_limits_rare_words(train_model: conftest.TrainModel) -> None:
    sentences = ["we saw Baker there", "we saw Baker here", "we saw baker now"]
    config = casewise.TrainingConfig(min_word_count=3, max_candidates=1)
    model = train_model(sentences, config)

    assert model.truecase("we saw baker now") == "we saw Baker now"


CAPITALIZE_CASES = [
    ("we live here", "We live here"),
    ('"we live here"', '"We live here"'),
    ("iphone is new", "iPhone is new"),
    ("3 cars", "3 cars"),
    ("", ""),
]


@pytest.mark.parametrize(("text", "expected"), CAPITALIZE_CASES)
def test_capitalize_first(
    trigram_model: casewise.Truecaser, text: str, expected: str
) -> None:
    assert trigram_model.truecase(text, capitalize_first=True) == expected


def test_unchanged_words_keep_their_encoding(
    trigram_model: casewise.Truecaser,
) -> None:
    text = unicodedata.normalize("NFD", "we met éa now")

    assert trigram_model.truecase(text) == text


def test_truecase_lines_reads_input_only_when_needed(
    trigram_model: casewise.Truecaser,
) -> None:
    lines_read = 0

    def read_forever() -> Iterator[str]:
        nonlocal lines_read
        while True:
            lines_read += 1
            yield "new york\n"

    result: Iterable[str] = trigram_model.truecase_lines(read_forever())

    assert next(iter(result)) == "New York\n"
    assert lines_read < 10_000
