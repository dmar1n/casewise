import gzip
from collections.abc import Callable
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from casewise import corpus, exceptions, tokenization

TOKENIZER = tokenization.UnicodeTokenizer()
TOKEN_CASES = [
    ("l'Italia", ["l", "'", "Italia"]),
    ("il-Belt", ["il", "-", "Belt"]),
    ("O\u2019Brien, 3.5%", ["O", "\u2019", "Brien", ",", "3", ".", "5", "%"]),
    ("E\u0301ire", ["E\u0301ire"]),
]
RUN_CASES = [
    # The capital of "The" is positional; the one of "Bob" is not.
    ("The man met Bob", [["man", "met", "Bob"]]),
    # These forms are informative even at the start.
    ("NASA met Bob", [["NASA", "met", "Bob"]]),
    ("iPhone sales", [["iPhone", "sales"]]),
    # A new sentence or quotation allows another positional capital.
    ("he left. She came", [["he", "left", "."], ["came"]]),
    ('he said "Go on"', [["he", "said", '"'], ["on", '"']]),
    ("BREAKING NEWS TODAY", []),
    ("DIE STRAßE IST LANG", []),
    ("", []),
]
UPPER_LINE_CASES = [
    ("BREAKING NEWS", True),
    # Some letters have no capital of their own.
    ("LEI Nº 5 DE MAIO", True),
    ("LE Iᵉʳ PRIX", True),
    ("DIE STRAßE IST LANG", True),
    # A short prefix can stay in lower case, as in Irish.
    ("RIALTAS NA hÉIREANN", True),
    ("ÉIRE agus NA hÉIREANN", False),
    ("NASA and ESA", False),
    ("THE iPhone", False),
    ("THE abcDEF", False),
    # No other word shows that the whole line is in capitals.
    ("mRNA", False),
    ("12.50 %", False),
    ("", False),
]
WRITERS: list[tuple[str, Callable[[bytes], bytes]]] = [("corpus.txt", bytes), ("corpus.txt.gz", gzip.compress)]


@pytest.mark.parametrize(("text", "expected"), TOKEN_CASES)
def test_tokenizer_splits_words_from_punctuation(text: str, expected: list[str]) -> None:
    assert corpus.split_tokens(text, TOKENIZER) == expected


@given(st.text())
def test_replacing_tokens_with_themselves_restores_the_text(text: str) -> None:
    spans = list(TOKENIZER.find_spans(text))
    tokens = [text[start:end] for start, end in spans]

    assert tokenization.replace_tokens(text, spans, tokens) == text


@pytest.mark.parametrize(("line", "expected"), UPPER_LINE_CASES)
def test_lines_in_capitals_are_recognised(line: str, expected: bool) -> None:
    # The capitals of such a line would teach a model wrong casing.
    assert corpus.is_upper_line(line) is expected


@pytest.mark.parametrize(("line", "expected"), RUN_CASES)
def test_informative_runs_leave_out_positional_capitals(line: str, expected: list[list[str]]) -> None:
    tokens = corpus.split_tokens(line, TOKENIZER)

    assert list(corpus.informative_runs(line, tokens)) == expected


@pytest.mark.parametrize(("name", "compress"), WRITERS)
@pytest.mark.parametrize("block_size", [1, 7, 1000])
def test_read_blocks_never_splits_a_line(
    tmp_path: Path, name: str, compress: Callable[[bytes], bytes], block_size: int
) -> None:
    lines = ["první řádek", "druhý", "", "poslední bez konce"]
    path = tmp_path / name
    path.write_bytes(compress("\n".join(lines).encode()))

    blocks = list(corpus.read_blocks([path], block_size))

    assert b"".join(blocks).decode().split("\n") == lines
    assert all(block.endswith(b"\n") for block in blocks[:-1])


def test_read_blocks_removes_a_byte_order_mark(tmp_path: Path) -> None:
    path = tmp_path / "corpus.txt"
    path.write_bytes(b"\xef\xbb\xbfword\n")

    assert list(corpus.read_blocks([path], 100)) == [b"word\n"]


def test_zst_files_are_not_mistaken_for_a_wrong_encoding(tmp_path: Path) -> None:
    # Files prepared with casewise 0.1.0 have this format.
    path = tmp_path / "train.txt.zst"
    path.write_bytes(b"\x28\xb5\x2f\xfd")

    with pytest.raises(exceptions.CorpusError, match=r"train\.txt\.zst: \.zst files are not supported"):
        list(corpus.read_blocks([path], 100))


def test_decode_lines_reports_where_the_encoding_is_wrong() -> None:
    with pytest.raises(exceptions.CorpusError, match=r"not valid UTF-8 near b'caf"):
        corpus.decode_lines("café".encode("latin-1"))
