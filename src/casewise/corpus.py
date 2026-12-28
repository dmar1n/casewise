"""Reading corpora and deciding which casing in them is informative."""

import codecs
import gzip
import io
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Final

import regex

from casewise import casing, constants, exceptions, tokenization

# A capital is also expected after a colon and inside an opening quotation mark.
# Apostrophes are left out because they mostly occur inside words.
_SENTENCE_START_MARK: Final = regex.compile(
    r"[\p{Sentence_Break=STerm}\p{Sentence_Break=ATerm}:…]"
    r"|[\p{Quotation_Mark}--['\u2018\u2019]]",
    flags=regex.VERSION1,
)
_WORD_CHARACTER: Final = regex.compile(r"[\p{L}\p{N}]")
_WORD: Final = regex.compile(r"[\p{L}\p{M}\p{N}]+")
_MAX_LOWER_PREFIX: Final = 2


def read_blocks(paths: Iterable[Path], block_size: int) -> Iterator[bytes]:
    """Read corpus files in blocks that always end at the end of a line.

    Files ending in ``.gz`` are decompressed while reading.

    Args:
        paths: UTF-8 text files with one sentence per line.
        block_size: Approximate size of a block in bytes, after decompression.

    Yields:
        Blocks of decompressed bytes, each ending at a line boundary.

    A ``.zst`` file raises `exceptions.CorpusError` because that format is unsupported.
    """
    for path in paths:
        with _open_binary(path) as file:
            block = file.read(block_size).removeprefix(codecs.BOM_UTF8)
            while block:
                yield block + file.readline()
                block = file.read(block_size)


def decode_lines(block: bytes) -> list[str]:
    """Return the normalised lines of a block.

    Args:
        block: UTF-8 encoded text.

    Returns:
        Normalised lines without line endings.

    Raises:
        exceptions.CorpusError: If the block is not valid UTF-8.
    """
    try:
        text = block.decode("utf-8")
    except UnicodeDecodeError as error:
        excerpt = block[max(0, error.start - 20) : error.end + 20]
        raise exceptions.CorpusError(f"The corpus is not valid UTF-8 near {excerpt!r}") from error
    return casing.normalize(text).split("\n")


def read_lines(paths: Iterable[Path], block_size: int = constants.DEFAULT_BLOCK_SIZE) -> Iterator[str]:
    """Read corpus files line by line, normalised and without line endings.

    Args:
        paths: UTF-8 text files with one sentence per line.
        block_size: Approximate block size in bytes after decompression.

    Yields:
        Normalised lines without line endings.
    """
    for block in read_blocks(paths, block_size):
        yield from decode_lines(block)


def split_tokens(text: str, tokenizer: tokenization.Tokenizer) -> list[str]:
    """Return the tokens of a line as strings.

    Args:
        text: Line to split.
        tokenizer: Tokenizer that defines token boundaries.

    Returns:
        Tokens in order.
    """
    return [text[start:end] for start, end in tokenizer.find_spans(text)]


def is_word(token: str) -> bool:
    """Tell words from numbers and punctuation, which have no casing to learn.

    Args:
        token: Token to check.

    Returns:
        Whether the token contains letters and is not numeric.
    """
    return any(map(str.isalpha, token)) and not token.isnumeric()


def is_upper_line(line: str) -> bool:
    """Tell whether all words of a line are written in capitals.

    Letters without a capital of their own, such as ``º`` and ``ß``, do not count.
    One or two lower-case letters before capitals, as in ``NA hÉIREANN``, are a prefix
    if another word is completely in capitals.

    Args:
        line: A line of text to check.

    Returns:
        True if all words with letters that have distinct uppercase forms are written in capitals.
    """
    has_upper_word = False
    for match in _WORD.finditer(line):
        word = match.group()
        flags = [letter.isupper() for letter in word if _has_own_capital(letter)]
        if not flags:
            continue
        if True not in flags:
            return False
        prefix_length = flags.index(True)
        if prefix_length > _MAX_LOWER_PREFIX or not all(flags[prefix_length:]):
            return False
        has_upper_word = has_upper_word or prefix_length == 0
    return has_upper_word


def _has_own_capital(letter: str) -> bool:
    """Tell whether a letter has a distinct uppercase form."""
    upper = letter.upper()
    return letter.isupper() or (upper != letter and len(upper) == 1)


def flag_sentence_starts(tokens: Sequence[str]) -> list[bool]:
    """Mark the words whose position alone could explain a capital.

    These are the first word of a line and any word after sentence-ending
    punctuation, a colon or an opening quotation mark.

    Args:
        tokens: Tokens of a line.

    Returns:
        A flag for each token, true when its position may explain its capitalization.
    """
    flags = []
    is_start = True
    for token in tokens:
        if _WORD_CHARACTER.search(token):
            flags.append(is_start)
            is_start = False
        else:
            flags.append(False)
            is_start = is_start or _SENTENCE_START_MARK.match(token) is not None
    return flags


def is_positional_capital(token: str, is_sentence_start: bool) -> bool:
    """Tell whether a capital says nothing about the true case of a word.

    Args:
        token: Token to check.
        is_sentence_start: Whether the token starts a sentence.

    Returns:
        Whether the token's title casing is explained by its position.
    """
    return is_sentence_start and casing.classify(token) is casing.CasingClass.TITLE


def informative_runs(line: str, tokens: Sequence[str]) -> Iterator[list[str]]:
    """Yield the stretches of a line whose casing can be learned from.

    Positional capitals are left out and end the current stretch, so no n-gram
    crosses them. Lines entirely in upper case yield nothing.

    Args:
        line: The complete line.
        tokens: The tokens of the line, from `split_tokens`.

    Yields:
        Consecutive token runs whose casing can be learned from.
    """
    if is_upper_line(line):
        return
    run: list[str] = []
    for token, is_start in zip(tokens, flag_sentence_starts(tokens), strict=True):
        if is_positional_capital(token, is_start):
            if run:
                yield run
            run = []
        else:
            run.append(token)
    if run:
        yield run


def _open_binary(path: Path) -> io.BufferedIOBase:
    match path.suffix:
        case ".gz":
            return gzip.open(path, "rb")
        case ".zst":
            # Read as plain text, it would look like a file with a wrong encoding.
            raise exceptions.CorpusError(
                f"Cannot read {path}: .zst files are not supported. Decompress the file or convert it to .gz"
            )
        case _:
            return path.open("rb")
