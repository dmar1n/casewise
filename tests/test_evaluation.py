import pytest

import casewise
from casewise import casing


def test_report_matches_a_hand_counted_example(trigram_model: casewise.Truecaser) -> None:
    # "The" is positional and the other lines have no usable casing, so 6 words count:
    # man, met, Merkel, in, zurich (kept lower) and Zork (unknown, restored wrongly).
    reference = ["The man met Merkel in Zork zurich", "ALL IN CAPITALS", "DIE STRAßE IST LANG"]

    report = casewise.evaluate(trigram_model, reference)

    title = report.class_scores[casing.CasingClass.TITLE]
    assert report.words == 6
    assert report.accuracy == pytest.approx(5 / 6)
    assert report.lowercase_accuracy == pytest.approx(4 / 6)
    assert report.unknown_words == 3
    assert report.unknown_accuracy == pytest.approx(2 / 3)
    assert (title.precision, title.recall, title.support) == (1.0, 0.5, 2)


def test_reference_without_words_is_an_error(trigram_model: casewise.Truecaser) -> None:
    with pytest.raises(ValueError, match="no words to compare"):
        casewise.evaluate(trigram_model, ["123", ""])
