"""Print the changelog entries of a release, for the release workflow.

Fails if the tag, the version in ``pyproject.toml`` and the changelog do not match.

Example:
    uv run --no-project scripts/extract_release_notes.py 0.1.0
"""

import re
import sys
import tomllib
from pathlib import Path


def extract_release_notes(tag: str, version: str, changelog: str) -> str:
    """Return the text below the heading of a version.

    Args:
        tag: Git tag of the release, such as ``0.1.0``.
        version: Version of the package.
        changelog: Changelog in the Keep a Changelog format.

    Returns:
        The notes without the heading, ending with a line break.

    Raises:
        ValueError: If the tag is not for this version, or the changelog has no dated
            entry with content for it.
    """
    if tag != version:
        raise ValueError(f"The tag {tag} does not match the version {version}")
    heading = rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}$"
    # The entry ends at the next version or at the links at the end of the file.
    entry = re.search(rf"{heading}\n(.*?)(?=^## |^\[[^\]]+\]: |\Z)", changelog, flags=re.DOTALL | re.MULTILINE)
    if entry is None or not entry[1].strip():
        raise ValueError(f"The changelog has no dated entry for version {version}")
    return entry[1].strip() + "\n"


def main() -> None:
    """Read the project files and print the notes for the tag given as argument."""
    project = Path(__file__).parents[1]
    settings = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    try:
        notes = extract_release_notes(
            sys.argv[1], settings["project"]["version"], (project / "CHANGELOG.md").read_text(encoding="utf-8")
        )
    except ValueError as error:
        sys.exit(str(error))
    sys.stdout.write(notes)


if __name__ == "__main__":
    main()
