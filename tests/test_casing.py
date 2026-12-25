import pytest
from hypothesis import given
from hypothesis import strategies as st

from casewise import casing

CLASS_CASES = [
    ("the", casing.CasingClass.LOWER),
    ("straße", casing.CasingClass.LOWER),
    ("The", casing.CasingClass.TITLE),
    ("A", casing.CasingClass.TITLE),
    ("Ελλάδα", casing.CasingClass.TITLE),
    ("NATO", casing.CasingClass.UPPER),
    ("София".upper(), casing.CasingClass.UPPER),
    ("iPhone", casing.CasingClass.MIXED),
    ("hÉireann", casing.CasingClass.MIXED),
    ("1990", casing.CasingClass.CASELESS),
    ("東京", casing.CasingClass.CASELESS),
]
DUTCH_PATTERNS = {"ij": (True, True)}
IRISH_PATTERNS = {"bhf": (False, False, True)}


@pytest.mark.parametrize(("word", "expected"), CLASS_CASES)
def test_classify_recognises_casing_in_any_script(
    word: str, expected: casing.CasingClass
) -> None:
    assert casing.classify(word) is expected


def test_lookup_key_keeps_different_german_words_apart() -> None:
    assert casing.lookup_key("Maße") != casing.lookup_key("Masse")


def test_lookup_key_ignores_how_accents_are_encoded() -> None:
    assert casing.lookup_key("E\u0301ire") == casing.lookup_key("\u00c9ire")


def test_to_upper_refuses_to_change_letters() -> None:
    # The upper case of ß is SS, which would turn straße into strasse.
    assert casing.to_upper("straße") is None


def test_to_capitalized_uses_the_title_form_of_croatian_digraphs() -> None:
    assert casing.to_capitalized("ǆep", {}) == "ǅep"


def test_to_capitalized_skips_words_starting_with_a_digit() -> None:
    assert casing.to_capitalized("1st", {}) is None


@given(st.text(min_size=1))
def test_generated_forms_never_change_the_word(text: str) -> None:
    key = casing.lookup_key(text)

    forms = [casing.to_upper(key), casing.to_capitalized(key, DUTCH_PATTERNS)]

    assert {casing.lookup_key(form) for form in forms if form is not None} <= {key}


def _learn_patterns(words: list[str]) -> dict[str, casing.CapitalPattern]:
    return casing.learn_capital_patterns(
        words, min_words=3, min_share=0.6, max_prefix=3
    )


def test_learn_capital_patterns_finds_exceptions_only() -> None:
    words = ["IJsland", "IJssel", "IJburg", "Italië", "Ierland", "Amsterdam", "ijs"]

    patterns = _learn_patterns(words)

    assert patterns == DUTCH_PATTERNS


def test_learn_capital_patterns_needs_enough_words() -> None:
    assert _learn_patterns(["IJsland", "IJssel"]) == {}


def test_learn_capital_patterns_skips_words_whose_length_changes() -> None:
    # The lower case of İ has two characters, so the capitals of these words no longer
    # line up with the letters of their lookup keys.
    assert _learn_patterns(["İZmir", "İZmit", "İZnik"]) == {}


SENTENCE_START_CASES = [
    ("ijs", DUTCH_PATTERNS, "IJs"),
    ("bhfuil", IRISH_PATTERNS, "Bhfuil"),
    ("iPhone", {}, "iPhone"),
    ("the", {}, "The"),
]


@pytest.mark.parametrize(("word", "patterns", "expected"), SENTENCE_START_CASES)
def test_capitalize_sentence_start(
    word: str, patterns: dict[str, casing.CapitalPattern], expected: str
) -> None:
    assert casing.capitalize_sentence_start(word, patterns) == expected
