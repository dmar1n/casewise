import pytest

from casewise import constants, vocabulary

WORD_IDS = vocabulary.index_words(["new", "New", "7"])
WORD_ID_CASES = [
    ("New", constants.FIRST_WORD_ID + 1),
    # A frequent number has its own contexts, like any other word.
    ("7", constants.FIRST_WORD_ID + 2),
    # All others share theirs, in any script, so that "in 1987" helps with "in 2031".
    ("1990", constants.NUMBER_ID),
    ("١٩٩٠", constants.NUMBER_ID),
    ("zork", constants.UNKNOWN_LOWER_ID),
    ("Zork", constants.UNKNOWN_TITLE_ID),
    ("ZORK", constants.UNKNOWN_UPPER_ID),
    ("zOrk", constants.UNKNOWN_MIXED_ID),
    ("東京", constants.UNKNOWN_CASELESS_ID),
]


@pytest.mark.parametrize(("token", "expected"), WORD_ID_CASES)
def test_unknown_tokens_are_grouped_by_kind(token: str, expected: int) -> None:
    assert vocabulary.find_word_id(token, WORD_IDS) == expected
