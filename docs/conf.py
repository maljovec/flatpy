"""Sphinx configuration for the flatpy documentation."""

import sys
from importlib.metadata import version as get_version
from pathlib import Path

# Local extensions
sys.path.insert(0, str(Path(__file__).parent / "_ext"))

project = "flatpy"
author = "Dan Maljovec"
copyright = "2019, Dan Maljovec"

# The installed package's version, which setuptools_scm derives from the git tag.
release = get_version("flatpy")
version = ".".join(release.split(".")[:3])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "function_pictures",
]

master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autodoc_member_order = "bysource"
autodoc_typehints = "description"

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

# Figures drawn by the function_pictures extension
plot_formats = [("png", 100), ("hires.png", 200)]
plot_html_show_source_link = False
plot_html_show_formats = False
