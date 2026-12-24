"""Sphinx configuration for the user documentation and the API reference."""

import importlib.metadata
import sys
from pathlib import Path

_EXAMPLES = Path(__file__).parent / "examples"

project = "casewise"
release = importlib.metadata.version(project)

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
# Single backticks in docstrings name Python objects. Names without an entry in the
# API reference are shown as plain code.
default_role = "py:obj"

# Lets pages link to each other's sections, such as `usage.md#large-corpora`.
myst_heading_anchors = 3

html_theme = "alabaster"
html_show_copyright = False
html_theme_options = {
    "description": importlib.metadata.metadata(project)["Summary"],
    "fixed_sidebar": True,
    "page_width": "1100px",
    "sidebar_width": "260px",
}

napoleon_numpy_docstring = False
# Constructors are left out: pydantic and dataclasses generate them from the attributes,
# and a model is created with `Truecaser.load`.
autodoc_class_signature = "separated"
autodoc_default_options = {"exclude-members": "__init__, __new__"}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"

# The examples on every page run in a temporary copy of the example files. Worker
# processes inherit the import path, so they can find the example tokenizer. Without
# __name__, code below `if __name__ == "__main__":` would be skipped silently.
sys.path.insert(0, str(_EXAMPLES))
doctest_global_setup = f"""
import os
import shutil
import tempfile

__name__ = "__main__"
_original_directory = os.getcwd()
_workspace = tempfile.TemporaryDirectory()
shutil.copytree({str(_EXAMPLES)!r}, _workspace.name, dirs_exist_ok=True)
os.chdir(_workspace.name)
"""
doctest_global_cleanup = """
os.chdir(_original_directory)
_workspace.cleanup()
"""
