import runpy
from collections.abc import Callable
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "extract_release_notes.py"
CHANGELOG = """# Changelog

## [Unreleased]

## [0.2.0] - 2027-01-31

### Fixed

- A bug.

## [0.1.0] - 2027-01-01

- First version.

[0.2.0]: https://example.org/0.2.0
"""


@pytest.fixture(scope="module")
def extract() -> Callable[[str, str, str], str]:
    function: Callable[[str, str, str], str] = runpy.run_path(str(SCRIPT))[
        "extract_release_notes"
    ]
    return function


def test_notes_hold_only_the_entries_of_the_release(
    extract: Callable[[str, str, str], str],
) -> None:
    assert extract("0.2.0", "0.2.0", CHANGELOG) == "### Fixed\n\n- A bug.\n"
    assert extract("0.1.0", "0.1.0", CHANGELOG) == "- First version.\n"


MISMATCHES = [
    ("0.3.0", "0.2.0", "does not match the version 0.2.0"),
    ("v0.2.0", "0.2.0", "does not match the version 0.2.0"),
    ("0.3.0", "0.3.0", "no dated entry for version 0.3.0"),
    ("0x2.0", "0x2.0", "no dated entry"),
]


@pytest.mark.parametrize(("tag", "version", "message"), MISMATCHES)
def test_a_forgotten_step_stops_the_release(
    extract: Callable[[str, str, str], str], tag: str, version: str, message: str
) -> None:
    # A published version can never be replaced on PyPI.
    with pytest.raises(ValueError, match=message):
        extract(tag, version, CHANGELOG)
