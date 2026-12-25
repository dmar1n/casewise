import gzip
import itertools
from pathlib import Path

import pytest

import casewise

LIMITS = casewise.ResourceLimits(workers=1)
SENTENCES = [f"Sentence number {number} is here." for number in range(100)]
# Position of the modification time in the header (RFC 1952).
GZIP_TIMESTAMP = slice(4, 8)


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _read(directory: Path) -> dict[str, list[str]]:
    return {
        path.name: gzip.decompress(path.read_bytes()).decode("utf-8").splitlines()
        for path in directory.iterdir()
    }


def test_every_sentence_ends_up_in_exactly_one_file(tmp_path: Path) -> None:
    raw_path = _write(tmp_path / "raw.txt", SENTENCES)

    report = casewise.prepare([raw_path], tmp_path / "corpus", limits=LIMITS)

    files = _read(tmp_path / "corpus")
    assert {name: len(lines) for name, lines in files.items()} == {
        "train.txt.gz": 90,
        "validation.txt.gz": 5,
        "test.txt.gz": 5,
    }
    assert sorted(itertools.chain(*files.values())) == sorted(SENTENCES)
    assert (report.training, report.validation, report.test) == (90, 5, 5)


def test_sentences_are_shuffled(tmp_path: Path) -> None:
    # Neighbouring lines often come from one document, so the files would otherwise
    # contain different kinds of text.
    raw_path = _write(tmp_path / "raw.txt", SENTENCES)

    casewise.prepare([raw_path], tmp_path / "corpus", limits=LIMITS)

    training = _read(tmp_path / "corpus")["train.txt.gz"]
    assert training != sorted(training, key=SENTENCES.index)


def test_lines_without_usable_casing_are_dropped_and_counted(tmp_path: Path) -> None:
    unusable = ["", "  \t", "12.50 %", "BREAKING NEWS"]
    raw_path = _write(tmp_path / "raw.txt", SENTENCES + unusable)

    report = casewise.prepare([raw_path], tmp_path / "corpus", limits=LIMITS)

    assert report == casewise.PreparationReport(
        lines=104,
        empty=2,
        without_letters=1,
        upper_case=1,
        duplicates=0,
        training=90,
        validation=5,
        test=5,
    )


DUPLICATE_CASES = [
    # The headline is less frequent, so its casing must not win.
    (["New Cars Sold", "new cars sold", "new cars sold"], "new cars sold"),
    # The last sigma of a Greek word has its own lower-case form, which DuckDB ignores.
    (["ένας ΔΡΌΜΟΣ", "ένας δρόμος", "ένας δρόμος"], "ένας δρόμος"),
    # An accented letter can be stored as one character or as two.
    (["the cafe\u0301", "the caf\u00e9"], "the caf\u00e9"),
    # White space around a sentence does not make it a different one.
    (["  we agree ", "we agree"], "we agree"),
]


@pytest.mark.parametrize(("variants", "expected"), DUPLICATE_CASES)
def test_only_the_most_frequent_casing_of_a_sentence_is_kept(
    tmp_path: Path, variants: list[str], expected: str
) -> None:
    # A second casing in another file would leak evaluation text into training.
    raw_path = _write(tmp_path / "raw.txt", variants + SENTENCES)

    report = casewise.prepare([raw_path], tmp_path / "corpus", limits=LIMITS)

    kept = itertools.chain(*_read(tmp_path / "corpus").values())
    assert set(kept) - set(SENTENCES) == {expected}
    assert report.duplicates == len(variants) - 1


def test_workers_blocks_and_input_order_do_not_change_the_result(
    tmp_path: Path,
) -> None:
    first = _write(tmp_path / "first.txt", SENTENCES[:50])
    second = _write(tmp_path / "second.txt", SENTENCES[40:])
    parallel = casewise.ResourceLimits(workers=3, block_size=50)

    one = casewise.prepare([first, second], tmp_path / "one", limits=LIMITS)
    many = casewise.prepare([second, first], tmp_path / "many", limits=parallel)

    assert one == many
    assert _read(tmp_path / "one") == _read(tmp_path / "many")


def test_files_do_not_record_when_they_were_written(tmp_path: Path) -> None:
    # Otherwise, preparing the same text again would give files that differ.
    raw_path = _write(tmp_path / "raw.txt", SENTENCES)

    casewise.prepare([raw_path], tmp_path / "corpus", limits=LIMITS)

    content = (tmp_path / "corpus" / "train.txt.gz").read_bytes()
    assert content[GZIP_TIMESTAMP] == bytes(4)


def test_another_validation_share_keeps_the_test_file(tmp_path: Path) -> None:
    # Results on the test file stay comparable.
    raw_path = _write(tmp_path / "raw.txt", SENTENCES)
    config = casewise.PreparationConfig(validation_share=0.2)

    casewise.prepare([raw_path], tmp_path / "default", limits=LIMITS)
    casewise.prepare([raw_path], tmp_path / "larger", config, limits=LIMITS)

    default, larger = _read(tmp_path / "default"), _read(tmp_path / "larger")
    assert len(larger["validation.txt.gz"]) == 20
    assert default["test.txt.gz"] == larger["test.txt.gz"]


def test_a_share_of_zero_leaves_the_file_out(tmp_path: Path) -> None:
    raw_path = _write(tmp_path / "raw.txt", SENTENCES)
    config = casewise.PreparationConfig(validation_share=0)

    casewise.prepare([raw_path], tmp_path / "corpus", config, limits=LIMITS)

    assert set(_read(tmp_path / "corpus")) == {"train.txt.gz", "test.txt.gz"}


def test_shares_must_leave_text_for_training() -> None:
    with pytest.raises(ValueError, match="leave no sentences for training"):
        casewise.PreparationConfig(validation_share=0.5, test_share=0.5)


TOO_SMALL_TEXTS = [
    ([], "divide: 0"),
    (["", "BREAKING NEWS"], "divide: 0"),
    (["One sentence.", "Another one."], "divide: 2"),
]


@pytest.mark.parametrize(("lines", "message"), TOO_SMALL_TEXTS)
def test_too_little_text_is_an_error_and_leaves_nothing_behind(
    tmp_path: Path, lines: list[str], message: str
) -> None:
    raw_path = _write(tmp_path / "raw.txt", lines)

    with pytest.raises(casewise.CorpusError, match=message):
        casewise.prepare([raw_path], tmp_path / "corpus", limits=LIMITS)

    assert list(tmp_path.iterdir()) == [raw_path]


def test_an_existing_directory_is_never_changed(tmp_path: Path) -> None:
    # It could hold the raw text, or the test file of an earlier evaluation.
    raw_path = _write(tmp_path / "raw.txt", SENTENCES)

    with pytest.raises(FileExistsError, match="already exists"):
        casewise.prepare([raw_path], tmp_path, limits=LIMITS)

    assert list(tmp_path.iterdir()) == [raw_path]
