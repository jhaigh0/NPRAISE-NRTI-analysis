"""Sphinx configuration for the nrti-analysis documentation.

The pages are Markdown (MyST). Build them with ``pixi run docs``.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The API pages read the package straight from src/, so the docs environment
# does not need it installed.
sys.path.insert(0, str(ROOT / "src"))

project = "nrti-analysis"
author = "Jonathan Haigh"
copyright = "2026, Jonathan Haigh"
release = re.search(
    r'^__version__ = "(.+)"$',
    (ROOT / "src" / "nrti_analysis" / "__init__.py").read_text(encoding="utf-8"),
    re.MULTILINE,
).group(1)
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinxcontrib.mermaid",
]

# Markdown: $...$ and $$...$$ for equations, ::: for directives, and
# anchors for the headings so that pages can link to sections.
myst_enable_extensions = ["dollarmath", "colon_fence", "deflist"]
myst_heading_anchors = 3
myst_fence_as_directive = ["mermaid"]

# The docstrings use both the Google style (Args:) and the NumPy style
# (Parameters), which napoleon reads both of.
napoleon_google_docstring = True
napoleon_numpy_docstring = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"members": True, "show-inheritance": False}
# Mantid, PyTorch and endf are heavy and only needed to run the code, not to
# document it.
autodoc_mock_imports = ["mantid", "torch", "safetensors", "endf"]

exclude_patterns = ["_build"]

html_theme = "furo"
html_title = f"nrti-analysis {release}"
html_static_path = []
